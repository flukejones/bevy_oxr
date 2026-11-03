//! Owned `XR_EXT_interaction_render_model` models and bounded native asset transfers.

use std::{ffi::CStr, ptr, str::Utf8Error, sync::Arc};

use bevy_log::warn;
use bevy_mod_xr::spaces::XrSpace;
use openxr::{
    AnyGraphics, Session, Space,
    raw::{InteractionRenderModelEXT as InteractionModelFns, RenderModelEXT as ModelFns},
    sys::{self, Handle as _},
};
use thiserror::Error;

use crate::{session::OxrSession, spaces::OxrSpaceOwner};

/// Bounds native enumeration, node arrays and GLB transfers before allocation.
#[derive(Clone, Copy)]
pub struct RenderModelLimits {
    /// Maximum models enumerated for one session; model order and count are otherwise arbitrary.
    pub models: u32,
    /// Maximum animatable nodes per model.
    pub nodes: u32,
    /// Maximum bytes in one self-contained GLB.
    pub asset_bytes: u32,
}

impl Default for RenderModelLimits {
    fn default() -> Self {
        Self {
            models: 32,
            nodes: 2048,
            asset_bytes: 64 * 1024 * 1024,
        }
    }
}

/// A native model failure, rejected capacity, or malformed runtime output.
#[derive(Debug, Error)]
pub enum RenderModelError {
    /// The original OpenXR status is retained.
    #[error("OpenXR render model: {0}")]
    Native(#[from] sys::Result),
    /// Native counts are rejected before sizing storage.
    #[error("render model {kind} count {requested} exceeds limit {limit}")]
    Limit {
        kind: &'static str,
        requested: u32,
        limit: u32,
    },
    /// Runtime output violates a fixed extension contract.
    #[error("invalid OpenXR render model output: {0}")]
    InvalidOutput(&'static str),
    /// Node names must be UTF-8 glTF names.
    #[error("render model node {index} has an invalid UTF-8 name: {source}")]
    Name { index: usize, source: Utf8Error },
}

/// Session-local access to the standard model extension pair.
pub struct InteractionRenderModels {
    session: Session<AnyGraphics>,
    models: ModelFns,
    interaction: InteractionModelFns,
    limits: RenderModelLimits,
}

impl InteractionRenderModels {
    /// Returns `None` unless both standard extensions were enabled on this instance.
    pub fn new(session: &OxrSession, limits: RenderModelLimits) -> Option<Self> {
        let extensions = session.instance().exts();
        Some(Self {
            session: session.0.clone(),
            models: extensions.ext_render_model?,
            interaction: extensions.ext_interaction_render_model?,
            limits,
        })
    }

    /// Reuses ID storage after action synchronization, initially and after the model-change event.
    /// IDs have no array-order meaning and are valid only in this session.
    pub fn enumerate(&self, ids: &mut Vec<sys::RenderModelIdEXT>) -> Result<(), RenderModelError> {
        read_bounded(
            ids,
            self.limits.models,
            "models",
            sys::RenderModelIdEXT::default(),
            |capacity, count, data| {
                // SAFETY: Session is retained and the helper supplies bounded initialized storage.
                unsafe {
                    (self.interaction.enumerate_interaction_render_model_ids)(
                        self.session.as_raw(),
                        ptr::null(),
                        capacity,
                        count,
                        data,
                    )
                }
            },
        )
    }

    /// Creates one enumerated model without requiring optional glTF extensions.
    /// The returned space retains its model and session across extraction.
    pub fn create(
        &self,
        id: sys::RenderModelIdEXT,
    ) -> Result<InteractionRenderModel, RenderModelError> {
        let info = sys::RenderModelCreateInfoEXT {
            ty: sys::RenderModelCreateInfoEXT::TYPE,
            next: ptr::null(),
            render_model_id: id,
            gltf_extension_count: 0,
            gltf_extensions: ptr::null(),
        };
        let mut handle = sys::RenderModelEXT::NULL;
        // SAFETY: Enabled extension, live session and initialized input/output storage.
        status(unsafe {
            (self.models.create_render_model)(self.session.as_raw(), &info, &mut handle)
        })?;
        let owner = Arc::new(ModelOwner {
            handle,
            session: self.session.clone(),
            functions: self.models,
        });
        let get_info = sys::RenderModelPropertiesGetInfoEXT {
            ty: sys::RenderModelPropertiesGetInfoEXT::TYPE,
            next: ptr::null(),
        };
        let mut properties = sys::RenderModelPropertiesEXT::out(ptr::null_mut());
        // SAFETY: Owner retains the new handle; successful output initializes all properties.
        status(unsafe {
            (self.models.get_render_model_properties)(
                owner.handle,
                &get_info,
                properties.as_mut_ptr(),
            )
        })?;
        let properties = unsafe { properties.assume_init() };
        limit(properties.animatable_node_count, self.limits.nodes, "nodes")?;
        let space_info = sys::RenderModelSpaceCreateInfoEXT {
            ty: sys::RenderModelSpaceCreateInfoEXT::TYPE,
            next: ptr::null(),
            render_model: owner.handle,
        };
        let mut space = sys::Space::NULL;
        // SAFETY: The model belongs to this live session and survives the child space.
        status(unsafe {
            (self.models.create_render_model_space)(self.session.as_raw(), &space_info, &mut space)
        })?;
        // SAFETY: Successful creation transferred one model-space handle for this session.
        let space = unsafe { Space::reference_from_raw(self.session.clone(), space) };
        let space = XrSpace::new(OxrSpaceOwner {
            space,
            _parent: Some(owner.clone()),
        });
        let count = usize::try_from(properties.animatable_node_count).map_err(|_| {
            RenderModelError::InvalidOutput("node count cannot address host storage")
        })?;
        Ok(InteractionRenderModel {
            space,
            cache_id: properties.cache_id,
            nodes: vec![sys::RenderModelNodeStateEXT::default(); count],
            owner,
            node_count: properties.animatable_node_count,
            limits: self.limits,
        })
    }
}

struct ModelOwner {
    handle: sys::RenderModelEXT,
    session: Session<AnyGraphics>,
    functions: ModelFns,
}
impl Drop for ModelOwner {
    fn drop(&mut self) {
        // SAFETY: Last owner; every native model space and asset request retains this owner.
        let result = unsafe { (self.functions.destroy_render_model)(self.handle) };
        if result.into_raw() < 0 {
            warn!("destroying OpenXR render model: {result:?}");
        }
    }
}

/// A runtime device model with reusable node state in the asset's ordered node-name domain.
pub struct InteractionRenderModel {
    /// Tracked model origin; render only when both position and orientation are tracked.
    pub space: XrSpace,
    /// Immutable asset identity for cache sharing within this instance.
    pub cache_id: sys::UuidEXT,
    /// Runtime node poses/visibility, indexed by `RenderModelAsset::node_names`.
    /// Poses replace each named node's full local transform relative to its glTF parent.
    /// Pose values of invisible nodes need not be used. Changing the length rejects the next update.
    pub nodes: Vec<sys::RenderModelNodeStateEXT>,
    owner: Arc<ModelOwner>,
    node_count: u32,
    limits: RenderModelLimits,
}

impl InteractionRenderModel {
    /// Fills the retained state array at predicted display time without reallocating.
    /// Failure hides all nodes instead of exposing stale visibility.
    pub fn update(&mut self, time: openxr::Time) -> Result<(), RenderModelError> {
        let result = if self.nodes.len() != self.node_count as usize {
            Err(RenderModelError::InvalidOutput(
                "node state length differs from model properties",
            ))
        } else {
            let info = sys::RenderModelStateGetInfoEXT {
                ty: sys::RenderModelStateGetInfoEXT::TYPE,
                next: ptr::null(),
                display_time: time,
            };
            let mut state = sys::RenderModelStateEXT {
                ty: sys::RenderModelStateEXT::TYPE,
                next: ptr::null_mut(),
                node_state_count: self.node_count,
                node_states: self.nodes.as_mut_ptr(),
            };
            // SAFETY: State storage has the exact count reported by this retained model.
            status(unsafe {
                (self.owner.functions.get_render_model_state)(self.owner.handle, &info, &mut state)
            })
        };
        if result.is_err() {
            for node in &mut self.nodes {
                node.is_visible = false.into();
            }
        }
        result
    }

    /// Retains the native model for a blocking asset read on a non-frame thread.
    pub fn asset_request(&self) -> RenderModelAssetRequest {
        RenderModelAssetRequest {
            owner: Arc::clone(&self.owner),
            cache_id: self.cache_id,
            node_count: self.node_count,
            limits: self.limits,
        }
    }
}

/// One owned, potentially slow runtime asset read. Drop stale session requests without publishing them.
pub struct RenderModelAssetRequest {
    owner: Arc<ModelOwner>,
    cache_id: sys::UuidEXT,
    node_count: u32,
    limits: RenderModelLimits,
}

/// Self-contained GLB and exact animatable node names, owned independently of the native session.
pub struct RenderModelAsset {
    /// Binary glTF with embedded buffers/textures and a runtime-selected default scene.
    pub data: Vec<u8>,
    /// Name order matches the model's node-state array; names identify glTF nodes uniquely.
    pub node_names: Vec<String>,
}

impl RenderModelAssetRequest {
    /// Loads GLB and node metadata. Call on a non-time-sensitive thread.
    pub fn load(self) -> Result<RenderModelAsset, RenderModelError> {
        let info = sys::RenderModelAssetCreateInfoEXT {
            ty: sys::RenderModelAssetCreateInfoEXT::TYPE,
            next: ptr::null(),
            cache_id: self.cache_id,
        };
        let mut handle = sys::RenderModelAssetEXT::NULL;
        // SAFETY: The retained model/session supplied this asset UUID.
        status(unsafe {
            (self.owner.functions.create_render_model_asset)(
                self.owner.session.as_raw(),
                &info,
                &mut handle,
            )
        })?;
        let asset = AssetOwner {
            handle,
            model: self.owner,
        };
        let get_info = sys::RenderModelAssetDataGetInfoEXT {
            ty: sys::RenderModelAssetDataGetInfoEXT::TYPE,
            next: ptr::null(),
        };
        let mut data = Vec::new();
        read_bounded(
            &mut data,
            self.limits.asset_bytes,
            "asset bytes",
            0,
            |capacity, count, bytes| {
                let mut output = sys::RenderModelAssetDataEXT {
                    ty: sys::RenderModelAssetDataEXT::TYPE,
                    next: ptr::null_mut(),
                    buffer_capacity_input: capacity,
                    buffer_count_output: 0,
                    buffer: bytes,
                };
                // SAFETY: Helper storage has `capacity` initialized bytes and asset is retained.
                let result = unsafe {
                    (asset.model.functions.get_render_model_asset_data)(
                        asset.handle,
                        &get_info,
                        &mut output,
                    )
                };
                *count = output.buffer_count_output;
                result
            },
        )?;
        if data.is_empty() {
            return Err(RenderModelError::InvalidOutput("empty GLB"));
        }
        let count = usize::try_from(self.node_count).map_err(|_| {
            RenderModelError::InvalidOutput("node count cannot address host storage")
        })?;
        let mut names = vec![
            sys::RenderModelAssetNodePropertiesEXT {
                unique_name: [0; sys::MAX_RENDER_MODEL_ASSET_NODE_NAME_SIZE_EXT]
            };
            count
        ];
        let get_info = sys::RenderModelAssetPropertiesGetInfoEXT {
            ty: sys::RenderModelAssetPropertiesGetInfoEXT::TYPE,
            next: ptr::null(),
        };
        let mut output = sys::RenderModelAssetPropertiesEXT {
            ty: sys::RenderModelAssetPropertiesEXT::TYPE,
            next: ptr::null_mut(),
            node_property_count: self.node_count,
            node_properties: names.as_mut_ptr(),
        };
        // SAFETY: Node storage has the exact bounded count reported by this model.
        status(unsafe {
            (asset.model.functions.get_render_model_asset_properties)(
                asset.handle,
                &get_info,
                &mut output,
            )
        })?;
        if output.node_property_count != self.node_count {
            return Err(RenderModelError::InvalidOutput(
                "asset node count differs from model",
            ));
        }
        let mut node_names = Vec::with_capacity(count);
        for (index, name) in names.iter().enumerate() {
            if !name.unique_name.contains(&0) {
                return Err(RenderModelError::InvalidOutput("unterminated node name"));
            }
            // SAFETY: The fixed initialized name array contains a NUL within its bounds.
            let name = unsafe { CStr::from_ptr(name.unique_name.as_ptr()) };
            node_names.push(
                name.to_str()
                    .map_err(|source| RenderModelError::Name { index, source })?
                    .to_owned(),
            );
        }
        Ok(RenderModelAsset { data, node_names })
    }
}

struct AssetOwner {
    handle: sys::RenderModelAssetEXT,
    model: Arc<ModelOwner>,
}
impl Drop for AssetOwner {
    fn drop(&mut self) {
        // SAFETY: This owner exclusively holds the completed native asset handle.
        let result = unsafe { (self.model.functions.destroy_render_model_asset)(self.handle) };
        if result.into_raw() < 0 {
            warn!("destroying OpenXR model asset: {result:?}");
        }
    }
}

fn limit(requested: u32, maximum: u32, kind: &'static str) -> Result<(), RenderModelError> {
    if requested > maximum {
        Err(RenderModelError::Limit {
            kind,
            requested,
            limit: maximum,
        })
    } else {
        Ok(())
    }
}

fn status(result: sys::Result) -> Result<(), RenderModelError> {
    if result.into_raw() < 0 {
        Err(result.into())
    } else {
        Ok(())
    }
}

fn read_bounded<T: Copy>(
    out: &mut Vec<T>,
    maximum: u32,
    kind: &'static str,
    initial: T,
    mut read: impl FnMut(u32, &mut u32, *mut T) -> sys::Result,
) -> Result<(), RenderModelError> {
    out.clear();
    for _ in 0..4 {
        let mut count = 0;
        status(read(0, &mut count, ptr::null_mut()))?;
        limit(count, maximum, kind)?;
        let length = usize::try_from(count)
            .map_err(|_| RenderModelError::InvalidOutput("count cannot address host storage"))?;
        out.resize(length, initial);
        if count == 0 {
            return Ok(());
        }
        let result = read(count, &mut count, out.as_mut_ptr());
        if result == sys::Result::ERROR_SIZE_INSUFFICIENT {
            out.clear();
            continue;
        }
        if result.into_raw() < 0 {
            out.clear();
            return Err(result.into());
        }
        if count as usize > out.len() {
            out.clear();
            return Err(RenderModelError::InvalidOutput(
                "output count exceeded supplied capacity",
            ));
        }
        out.truncate(count as usize);
        return Ok(());
    }
    Err(sys::Result::ERROR_SIZE_INSUFFICIENT.into())
}

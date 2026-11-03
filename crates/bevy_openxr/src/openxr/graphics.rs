// #[cfg(all(feature = "d3d12", windows))]
// mod d3d12;
#[cfg(all(feature = "metal", target_os = "macos"))]
pub mod metal;
#[cfg(feature = "vulkan")]
pub mod vulkan;

use std::{
    any::{Any, TypeId},
    ffi::CStr,
};

use bevy_ecs::resource::Resource;
use bevy_math::UVec2;
use bevy_render::settings::{WgpuSettings, WgpuSettingsPriority};
use openxr::{FrameStream, FrameWaiter, Session};

use crate::{
    session::OxrSessionCreateNextChain,
    types::{AppInfo, OxrExtensions, Result, WgpuGraphics},
};

/// This is an extension trait to the [`Graphics`](openxr::Graphics) trait and is how the graphics API should be interacted with.
///
/// # Safety
/// Backends must select the runtime-required native device and use the same submission
/// queue for wgpu and OpenXR. Imported image destruction must release only retained
/// application references, after the supplied native-owner callback can safely run.
pub unsafe trait GraphicsExt: openxr::Graphics {
    /// Wrap the graphics specific type into the [GraphicsWrap] enum
    fn wrap<T: GraphicsType>(item: T::Inner<Self>) -> GraphicsWrap<T>;
    /// Returns all of the required openxr extensions to use this graphics API.
    fn required_exts() -> OxrExtensions;
    /// Convert from wgpu format to the graphics format
    fn from_wgpu_format(format: wgpu::TextureFormat) -> Option<Self::Format>;
    /// Convert from the graphics format to wgpu format
    fn into_wgpu_format(format: Self::Format) -> Option<wgpu::TextureFormat>;
    /// Convert an API specific swapchain image to a [`Texture`](wgpu::Texture).
    ///
    /// # Safety
    ///
    /// `image` must belong to `device`, with the negotiated format, extent, two array
    /// layers, one mip and one sample. `owner` must retain its native swapchain until
    /// the HAL releases the image. GPU access is restricted to acquired, waited frames.
    unsafe fn to_wgpu_img(
        image: Self::SwapchainImage,
        device: &wgpu::Device,
        format: wgpu::TextureFormat,
        resolution: UVec2,
        owner: wgpu_hal::DropCallback,
    ) -> Result<wgpu::Texture>;
    /// Initialize graphics for this backend and return a [`WgpuGraphics`] for bevy and an API specific [Self::SessionCreateInfo] for openxr
    fn init_graphics(
        app_info: &AppInfo,
        instance: &openxr::Instance,
        system_id: openxr::SystemId,
        cfg: Option<&OxrManualGraphicsConfig>,
        settings: &WgpuSettings,
    ) -> Result<(WgpuGraphics, Self::SessionCreateInfo)>;
    /// Creates a native session whose drop guard retains its graphics resources through destruction.
    ///
    /// # Safety
    /// The binding handles must belong to the device and queue retained by `drop_guard`.
    /// Implementations must transfer that guard to the native session owner.
    unsafe fn create_session(
        instance: &openxr::Instance,
        system_id: openxr::SystemId,
        info: &Self::SessionCreateInfo,
        session_create_info_chain: &mut OxrSessionCreateNextChain,
        drop_guard: Box<dyn Any + Send + Sync>,
    ) -> openxr::Result<(Session<Self>, FrameWaiter, FrameStream<Self>)>;
    fn init_fallback_graphics(
        app_info: &AppInfo,
        cfg: &OxrManualGraphicsConfig,
        settings: &WgpuSettings,
    ) -> Result<WgpuGraphics>;
}

#[derive(Resource)]
pub struct OxrManualGraphicsConfig {
    pub fallback_backend: GraphicsBackend,
    pub vk_instance_exts: Vec<&'static CStr>,
    pub vk_device_exts: Vec<&'static CStr>,
}

/// A type that can be used in [`GraphicsWrap`].
///
/// # Example
///
/// ```
/// pub struct XrSession(GraphicsWrap<XrSession>);
///
/// impl GraphicsType for XrSession {
///     type Inner<G: GraphicsExt> = openxr::Session<G>;
/// }
///
/// ```
///
/// In this example, `GraphicsWrap<XrSession>` is now an enum with variants for each graphics API. The enum can be matched to get the graphics specific inner type.
pub trait GraphicsType {
    type Inner<G: GraphicsExt>;
}

impl GraphicsType for () {
    type Inner<G: GraphicsExt> = ();
}

/// This is a special variant of [GraphicsWrap] using the unit struct as the inner type. This is to simply represent a graphics backend without storing data.
pub type GraphicsBackend = GraphicsWrap<()>;

impl GraphicsBackend {
    const ALL: &'static [Self] = &[
        #[cfg(feature = "vulkan")]
        Self::Vulkan(()),
        #[cfg(all(feature = "metal", target_os = "macos"))]
        Self::Metal(()),
        // #[cfg(all(feature = "d3d12", windows))]
        // Self::D3D12(()),
    ];

    pub fn available_backends(exts: &OxrExtensions) -> Vec<Self> {
        Self::ALL
            .iter()
            .copied()
            .filter(|backend| backend.is_available(exts))
            .collect()
    }

    pub fn is_available(&self, exts: &OxrExtensions) -> bool {
        self.required_exts().is_available(exts)
    }

    pub fn required_exts(&self) -> OxrExtensions {
        graphics_match!(
            self;
            _ => Api::required_exts()
        )
    }
}

/// This struct is for creating agnostic objects for OpenXR graphics API specific structs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GraphicsWrap<T: GraphicsType> {
    #[cfg(feature = "vulkan")]
    Vulkan(T::Inner<openxr::Vulkan>),
    #[cfg(all(feature = "metal", target_os = "macos"))]
    Metal(T::Inner<openxr::Metal>),
    // #[cfg(all(feature = "d3d12", windows))]
    // D3D12(T::Inner<openxr::D3D12>),
}

impl<T: GraphicsType> GraphicsWrap<T> {
    /// Returns the name of the graphics api this struct is using.
    pub fn graphics_name(&self) -> &'static str {
        graphics_match!(
            self;
            _ => std::any::type_name::<Api>()
        )
    }

    fn graphics_type(&self) -> TypeId {
        graphics_match!(
            self;
            _ => TypeId::of::<Api>()
        )
    }

    /// Checks if this struct is using the wanted graphics api.
    pub fn using_graphics<G: GraphicsExt + 'static>(&self) -> bool {
        self.graphics_type() == TypeId::of::<G>()
    }

    /// Checks if the two values are both using the same graphics backend
    pub fn using_graphics_of_val<V: GraphicsType>(&self, other: &GraphicsWrap<V>) -> bool {
        self.graphics_type() == other.graphics_type()
    }
}

/// This macro can be used to quickly run the same code for every variant of [GraphicsWrap].
/// The first argument should be an expression that returns either a reference or owned value of [GraphicsWrap].
/// The second argument should be a match arm with the pattern for the inner type.
///
/// # Example
///
/// ```
/// pub struct OxrFrameStream(GraphicsWrap<OxrFrameStream>);
///
/// impl GraphicsType for OxrFrameStream {
///     // Here is the inner type
///     type Inner<G: GraphicsExt> = openxr::FrameStream<G>;
/// }
///
/// fn begin(frame_stream: &mut OxrFrameStream) {
///     graphics_match! {
///         // get the inner 'GraphicsWrap' struct
///         &mut frame_stream.0;
///         // now we can handle every match arm with a single arm
///         // important: the first pattern here represents the inner type of `GraphicsWrap`
///         // it is already destructured for you.
///         stream => stream.begin();
///     }
/// }
/// ```
///
/// Additionally, if you want the type that implements `GraphicsExt` in the scope of the match body, you can access that type through the type alias `Api`.
macro_rules! graphics_match {
    (
        $field:expr;
        $var:pat => $expr:expr $(=> $($return:tt)*)?
    ) => {
        match $field {
            #[cfg(feature = "vulkan")]
            $crate::graphics::GraphicsWrap::Vulkan($var) => {
                #[allow(unused)]
                type Api = openxr::Vulkan;
                graphics_match!(@arm_impl Vulkan; $expr $(=> $($return)*)?)
            },
            #[cfg(all(feature = "metal", target_os = "macos"))]
            $crate::graphics::GraphicsWrap::Metal($var) => {
                #[allow(unused)]
                type Api = openxr::Metal;
                graphics_match!(@arm_impl Metal; $expr $(=> $($return)*)?)
            },
            // #[cfg(all(feature = "d3d12", windows))]
            // $crate::graphics::GraphicsWrap::D3D12($var) => {
            //     #[allow(unused)]
            //     type Api = openxr::D3D12;
            //     graphics_match!(@arm_impl D3D12; $expr $(=> $($return)*)?)
            // },
        }
    };

    (
        @arm_impl
        $variant:ident;
        $expr:expr => $wrap_ty:ty
    ) => {
        $crate::graphics::GraphicsWrap::<$wrap_ty>::$variant($expr)
    };

    (
        @arm_impl
        $variant:ident;
        $expr:expr
    ) => {
        $expr
    };
}

pub(crate) use graphics_match;

pub(crate) fn device_features_and_limits(
    adapter_features: wgpu::Features,
    adapter_limits: wgpu::Limits,
    device_type: wgpu::DeviceType,
    settings: &WgpuSettings,
) -> (wgpu::Features, wgpu::Limits) {
    let (mut features, mut limits) =
        if matches!(settings.priority, WgpuSettingsPriority::Functionality) {
            let mut features = adapter_features;
            if device_type == wgpu::DeviceType::DiscreteGpu {
                features.remove(wgpu::Features::MAPPABLE_PRIMARY_BUFFERS);
            }
            (features, adapter_limits)
        } else {
            (wgpu::Features::empty(), settings.limits.clone())
        };
    if let Some(disabled) = settings.disabled_features {
        features.remove(disabled);
    }
    features |= settings.features;
    if let Some(constrained) = &settings.constrained_limits {
        limits = limits.or_worse_values_from(constrained);
    }
    (features, limits)
}

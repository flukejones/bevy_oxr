use bevy_app::{App, Plugin, PostUpdate};
use bevy_camera::{Camera, ManualTextureViewHandle, Projection, RenderTarget};
use bevy_ecs::{
    entity::Entity,
    schedule::{IntoScheduleConfigs as _, SystemSet},
    system::{Commands, Query, Res, ResMut},
    world::World,
};
use bevy_log::{debug_span, error, info, warn};
use bevy_render::{
    Render, RenderApp,
    extract_resource::ExtractResourcePlugin,
    pipelined_rendering::PipelinedRenderingPlugin,
    render_resource::TextureView,
    texture::{ManualTextureView, ManualTextureViews},
    view::ExtractedView,
};

use bevy_mod_xr::{
    camera::{Fov, XrCamera, XrProjection, XrViewInit, calculate_projection},
    session::{
        XrFirst, XrHandleEvents, XrPreDestroySession, XrRenderSystems, XrRootTransform,
        XrSessionCreated, XrState,
    },
    spaces::XrPrimaryReferenceSpace,
};
use bevy_transform::{TransformSystems, components::Transform};
use openxr::{ViewStateFlags, sys};
use std::ptr;

use crate::{helper_traits::ToTransform as _, init::should_run_frame_loop, resources::*};
use crate::{layer_builder::ProjectionLayer, session::OxrSession};

use super::environment_blend_mode::OxrEnvironmentBlendModes;
use crate::spaces::OxrSpaceExt;

#[derive(Debug, Hash, PartialEq, Eq, Clone, Copy, SystemSet)]
pub struct OxrRenderBegin;

#[derive(Debug, Hash, PartialEq, Eq, Clone, Copy, SystemSet)]
pub struct OxrRenderEnd;

pub struct OxrRenderPlugin {
    pub spawn_cameras: bool,
    pub default_wait_frame: bool,
}

impl Default for OxrRenderPlugin {
    fn default() -> Self {
        Self {
            spawn_cameras: true,
            default_wait_frame: true,
        }
    }
}

#[derive(SystemSet, Debug, Hash, PartialEq, Eq, Clone, Copy)]
pub struct OxrWaitFrameSystem;

impl Plugin for OxrRenderPlugin {
    fn build(&self, app: &mut App) {
        if app.is_plugin_added::<PipelinedRenderingPlugin>() {
            app.init_resource::<Pipelined>();
        }

        app.add_plugins((
            ExtractResourcePlugin::<OxrFrameState>::default(),
            ExtractResourcePlugin::<OxrCurrentSessionConfig>::default(),
            ExtractResourcePlugin::<OxrSwapchainImages>::default(),
            ExtractResourcePlugin::<OxrViews>::default(),
        ))
        .add_systems(XrPreDestroySession, clean_views);
        if self.default_wait_frame {
            app.add_systems(
                XrFirst,
                wait_frame
                    .run_if(should_run_frame_loop)
                    .in_set(OxrWaitFrameSystem)
                    .in_set(XrHandleEvents::FrameLoop),
            );
        }
        app.add_systems(
            XrFirst,
            update_cameras
                .after(OxrWaitFrameSystem)
                .in_set(XrHandleEvents::FrameLoop),
        )
        .add_systems(
            XrSessionCreated,
            if self.spawn_cameras {
                init_views::<true>
            } else {
                init_views::<false>
            }
            .in_set(XrViewInit),
        )
        .add_systems(
            PostUpdate,
            (locate_views, update_views)
                .before(TransformSystems::Propagate)
                .chain()
                .run_if(should_run_frame_loop),
        )
        .init_resource::<OxrViews>();

        let render_app = app.sub_app_mut(RenderApp);

        render_app
            .add_systems(XrPreDestroySession, clean_views)
            .add_systems(
                Render,
                (
                    begin_frame,
                    insert_texture_views,
                    locate_views,
                    update_views_render_world,
                    wait_image,
                )
                    .chain()
                    .in_set(XrRenderSystems::PreRender)
                    .run_if(should_run_frame_loop),
            )
            .add_systems(
                Render,
                (release_image, end_frame)
                    .chain()
                    .run_if(should_run_frame_loop)
                    .in_set(XrRenderSystems::PostRender),
            )
            .insert_resource(OxrRenderLayers(vec![Box::new(ProjectionLayer)]));
    }
}

pub const XR_TEXTURE_INDEX: u32 = 3383858418;

pub fn clean_views(
    mut manual_texture_views: ResMut<ManualTextureViews>,
    mut commands: Commands,
    cam_query: Query<(Entity, &XrCamera)>,
) {
    for index in 0..2 {
        manual_texture_views.remove(&ManualTextureViewHandle(XR_TEXTURE_INDEX + index));
    }
    for (e, _) in &cam_query {
        commands.entity(e).despawn();
    }
}

pub fn init_views<const SPAWN_CAMERAS: bool>(
    graphics_info: Res<OxrCurrentSessionConfig>,
    mut manual_texture_views: ResMut<ManualTextureViews>,
    swapchain_images: Res<OxrSwapchainImages>,
    mut commands: Commands,
) {
    let temp_views = swapchain_images
        .first()
        .expect("a stereo swapchain has images");
    for index in 0..2 {
        let _span = debug_span!("xr_init_view").entered();
        info!("XrCamera resolution: {}", graphics_info.resolution);
        let view_handle = add_texture_view(
            &mut manual_texture_views,
            &temp_views[index as usize],
            &graphics_info,
            index,
        );
        if SPAWN_CAMERAS {
            commands.spawn((
                Camera {
                    is_active: false,
                    ..Default::default()
                },
                RenderTarget::TextureView(view_handle),
                XrCamera(index),
                Projection::custom(XrProjection::default()),
            ));
        }
    }
}

pub fn wait_frame(mut frame_waiter: ResMut<OxrFrameWaiter>, mut commands: Commands) {
    let state = frame_waiter.wait().expect("Failed to wait frame");
    commands.insert_resource(OxrFrameState(state));
}

pub fn update_cameras(
    frame_state: Option<Res<OxrFrameState>>,
    started: Option<Res<OxrSessionStarted>>,
    state: Option<Res<XrState>>,
    session: Option<Res<OxrSession>>,
    mut cameras: Query<(&mut Camera, &mut RenderTarget, &XrCamera)>,
) {
    let active = should_run_frame_loop(started, state, session)
        && frame_state.is_some_and(|frame| frame.should_render);
    for (mut camera, mut target, xr_camera) in &mut cameras {
        let handle = ManualTextureViewHandle(XR_TEXTURE_INDEX + xr_camera.0);
        // The FFI target uses one manual-view handle; unchanged targets need no camera preparation.
        if !matches!(&*target, RenderTarget::TextureView(current) if *current == handle) {
            *target = RenderTarget::TextureView(handle);
        }
        if camera.is_active != active {
            camera.is_active = active;
        }
    }
}

pub fn locate_views(
    session: Res<OxrSession>,
    ref_space: Res<XrPrimaryReferenceSpace>,
    frame_state: Res<OxrFrameState>,
    mut openxr_views: ResMut<OxrViews>,
    pipelined: Option<Res<Pipelined>>,
) {
    let time = if pipelined.is_some() {
        openxr::Time::from_nanos(
            frame_state.predicted_display_time.as_nanos()
                + frame_state.predicted_display_period.as_nanos(),
        )
    } else {
        frame_state.predicted_display_time
    };
    openxr_views.flags = ViewStateFlags::EMPTY;
    let Some(base) = ref_space.openxr_space() else {
        return;
    };
    let info = sys::ViewLocateInfo {
        ty: sys::ViewLocateInfo::TYPE,
        next: ptr::null(),
        view_configuration_type: openxr::ViewConfigurationType::PRIMARY_STEREO,
        display_time: time,
        space: base.as_raw(),
    };
    let mut state = sys::ViewState::out(ptr::null_mut());
    let mut views = [sys::View::out(ptr::null_mut()); 2];
    let mut count = 0;
    // SAFETY: Stereo storage has two correctly initialized output headers. The retained
    // session and reference space remain alive for this call. Only valid pose fields
    // and always-initialized FOVs are read after successful output of exactly two views.
    let result = unsafe {
        (session.instance().fp().locate_views)(
            session.as_raw(),
            &info,
            state.as_mut_ptr(),
            2,
            &mut count,
            views.as_mut_ptr().cast(),
        )
    };
    if result.into_raw() < 0 || count != 2 {
        warn!("failed to locate stereo views: {result:?}, count {count}");
        return;
    }
    let flags = unsafe { (*state.as_ptr()).view_state_flags };
    for (view, native) in openxr_views.views.iter_mut().zip(&views) {
        let native = native.as_ptr();
        // SAFETY: Success initializes FOV; pose components are read only under their validity flags.
        unsafe {
            view.fov = *ptr::addr_of!((*native).fov);
            if flags.contains(ViewStateFlags::ORIENTATION_VALID) {
                view.pose.orientation = *ptr::addr_of!((*native).pose.orientation);
            }
            if flags.contains(ViewStateFlags::POSITION_VALID) {
                view.pose.position = *ptr::addr_of!((*native).pose.position);
            }
        }
    }
    openxr_views.flags = flags;
}

pub fn update_views(
    mut query: Query<(&mut Transform, &mut Projection, &XrCamera)>,
    views: ResMut<OxrViews>,
) {
    for (mut transform, mut projection, camera) in query.iter_mut() {
        let Some(view) = views.views.get(camera.0 as usize) else {
            continue;
        };
        let projection = match projection.as_mut() {
            Projection::Custom(custom) => custom.get_mut::<XrProjection>().unwrap(),
            _ => unreachable!(),
        };

        let projection_matrix = calculate_projection(
            projection.near,
            Fov {
                angle_left: view.fov.angle_left,
                angle_right: view.fov.angle_right,
                angle_down: view.fov.angle_down,
                angle_up: view.fov.angle_up,
            },
        );
        projection.projection_matrix = projection_matrix;

        *transform = view.pose.to_transform();
    }
}

/// Applies the same late eye pose and FOV that the compositor's projection layer consumes.
pub fn update_views_render_world(
    views: Res<OxrViews>,
    root: Res<XrRootTransform>,
    mut query: Query<(&mut ExtractedView, &XrCamera)>,
) {
    for (mut extracted_view, camera) in query.iter_mut() {
        let Some(view) = views.views.get(camera.0 as usize) else {
            continue;
        };
        extracted_view.world_from_view = root.0.mul_transform(view.pose.to_transform());
        extracted_view.clip_from_view = calculate_projection(
            extracted_view.clip_from_view.w_axis.z,
            Fov {
                angle_left: view.fov.angle_left,
                angle_right: view.fov.angle_right,
                angle_down: view.fov.angle_down,
                angle_up: view.fov.angle_up,
            },
        );
        extracted_view.clip_from_world = None;
    }
}

/// # Safety
/// Images inserted into texture views here should not be written to until [`wait_image`] is ran
pub fn insert_texture_views(
    swapchain_images: Res<OxrSwapchainImages>,
    mut swapchain: ResMut<OxrSwapchain>,
    mut manual_texture_views: ResMut<ManualTextureViews>,
    graphics_info: Res<OxrCurrentSessionConfig>,
    frame_state: Res<OxrFrameState>,
) {
    if !frame_state.should_render {
        return;
    }
    let index = swapchain.acquire_image().expect("Failed to acquire image");
    let views = &swapchain_images[index as usize];

    for i in 0..2 {
        let _span = debug_span!("xr_insert_texture_view").entered();
        add_texture_view(
            &mut manual_texture_views,
            &views[i as usize],
            &graphics_info,
            i,
        );
    }
}

pub fn wait_image(mut swapchain: ResMut<OxrSwapchain>, state: Res<OxrFrameState>) {
    if state.should_render {
        swapchain
            .wait_image(openxr::Duration::INFINITE)
            .expect("Failed to wait image");
    }
}

pub fn add_texture_view(
    manual_texture_views: &mut ManualTextureViews,
    view: &TextureView,
    info: &OxrCurrentSessionConfig,
    index: u32,
) -> ManualTextureViewHandle {
    let view = ManualTextureView {
        texture_view: view.clone(),
        size: info.resolution,
        view_format: info.format,
    };
    let handle = ManualTextureViewHandle(XR_TEXTURE_INDEX + index);
    manual_texture_views.insert(handle, view);
    handle
}

pub fn begin_frame(mut frame_stream: ResMut<OxrFrameStream>) {
    frame_stream.begin().expect("Failed to begin frame");
}

pub fn release_image(mut swapchain: ResMut<OxrSwapchain>, state: Res<OxrFrameState>) {
    if !state.should_render {
        return;
    }
    #[cfg(target_os = "android")]
    jni::JavaVM::singleton()
        .unwrap()
        .attach_current_thread(|_env| -> jni::errors::Result<()> { Ok(()) })
        .unwrap();
    let _span = debug_span!("xr_release_image").entered();
    swapchain.release_image().unwrap();
}

pub fn end_frame(world: &mut World) {
    #[cfg(target_os = "android")]
    jni::JavaVM::singleton()
        .unwrap()
        .attach_current_thread(|_env| -> jni::errors::Result<()> { Ok(()) })
        .unwrap();
    world.resource_scope::<OxrFrameStream, ()>(|world, mut frame_stream| {
        let mut layers = vec![];
        let frame_state = world.resource::<OxrFrameState>();
        let _span = debug_span!("get layers").entered();
        if frame_state.should_render {
            for layer in world.resource::<OxrRenderLayers>().iter() {
                if let Some(layer) = layer.get(world) {
                    layers.push(layer);
                }
            }
        }
        drop(_span);
        let layers: Vec<_> = layers.iter().map(Box::as_ref).collect();
        let _span = debug_span!("xr_end_frame").entered();
        if let Err(e) = frame_stream.end(
            frame_state.predicted_display_time,
            world.resource::<OxrEnvironmentBlendModes>().blend_mode(),
            &layers,
        ) {
            error!("Failed to end frame stream: {e}");
        }
    });
}

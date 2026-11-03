use bevy_app::{App, Plugin, PreUpdate};
use bevy_ecs::{
    component::Component,
    schedule::IntoScheduleConfigs as _,
    system::{Query, Res},
};
use bevy_math::Isometry3d;
use bevy_mod_xr::spaces::{
    XrPrimaryReferenceSpace, XrReferenceSpace, XrSpace, XrSpaceLocationFlags, XrSpaceSyncSet,
    XrSpaceVelocityFlags, XrVelocity,
};
use bevy_transform::components::Transform;
use openxr::{
    Action, Path, Posef, ReferenceSpaceType, Space, SpaceLocationFlags, SpaceVelocityFlags,
};
use std::{any::Any, sync::Arc};

use crate::{
    helper_traits::{ToPosef, ToQuat, ToVec3},
    openxr_session_running,
    resources::{OxrFrameState, Pipelined},
    session::OxrSession,
};

/// Updates tracked spaces from their retained native OpenXR owners.
pub struct OxrSpatialPlugin;
impl Plugin for OxrSpatialPlugin {
    fn build(&self, app: &mut App) {
        app.add_systems(
            PreUpdate,
            update_space_transforms
                .in_set(XrSpaceSyncSet)
                .run_if(openxr_session_running),
        )
        .register_required_components::<XrSpaceLocationFlags, OxrSpaceLocationFlags>()
        .register_required_components::<XrSpaceVelocityFlags, OxrSpaceVelocityFlags>();
    }
}

/// Native validity and tracking flags from the latest location attempt.
#[derive(Clone, Copy, Component, Default)]
pub struct OxrSpaceLocationFlags(pub SpaceLocationFlags);
impl OxrSpaceLocationFlags {
    /// The latest position may be read.
    pub fn pos_valid(&self) -> bool {
        self.0.contains(SpaceLocationFlags::POSITION_VALID)
    }
    /// The runtime currently tracks position.
    pub fn pos_tracked(&self) -> bool {
        self.0.contains(SpaceLocationFlags::POSITION_TRACKED)
    }
    /// The latest orientation may be read.
    pub fn rot_valid(&self) -> bool {
        self.0.contains(SpaceLocationFlags::ORIENTATION_VALID)
    }
    /// The runtime currently tracks orientation.
    pub fn rot_tracked(&self) -> bool {
        self.0.contains(SpaceLocationFlags::ORIENTATION_TRACKED)
    }
}

/// Native velocity validity from the latest location attempt.
#[derive(Clone, Copy, Component, Default)]
pub struct OxrSpaceVelocityFlags(pub SpaceVelocityFlags);
impl OxrSpaceVelocityFlags {
    /// The latest linear velocity may be read.
    pub fn linear_valid(&self) -> bool {
        self.0.contains(SpaceVelocityFlags::LINEAR_VALID)
    }
    /// The latest angular velocity may be read.
    pub fn angular_valid(&self) -> bool {
        self.0.contains(SpaceVelocityFlags::ANGULAR_VALID)
    }
}

#[allow(clippy::type_complexity)]
fn update_space_transforms(
    default_ref_space: Res<XrPrimaryReferenceSpace>,
    pipelined: Option<Res<Pipelined>>,
    frame_state: Res<OxrFrameState>,
    mut query: Query<(
        &mut Transform,
        &XrSpace,
        Option<&mut XrVelocity>,
        Option<&XrReferenceSpace>,
        &mut OxrSpaceLocationFlags,
        &mut XrSpaceLocationFlags,
        Option<&mut OxrSpaceVelocityFlags>,
        Option<&mut XrSpaceVelocityFlags>,
    )>,
) {
    let time = if pipelined.is_some() {
        openxr::Time::from_nanos(
            frame_state.predicted_display_time.as_nanos()
                + frame_state.predicted_display_period.as_nanos(),
        )
    } else {
        frame_state.predicted_display_time
    };
    for (
        mut transform,
        space,
        velocity,
        ref_space,
        mut flags,
        mut tracked,
        mut velocity_flags,
        mut xr_velocity_flags,
    ) in &mut query
    {
        if let Some(flags) = velocity_flags.as_mut() {
            flags.0 = SpaceVelocityFlags::EMPTY;
        }
        if let Some(flags) = xr_velocity_flags.as_mut() {
            flags.linear_valid = false;
            flags.angular_valid = false;
        }
        let base = ref_space.unwrap_or(&default_ref_space).openxr_space();
        let native = space.openxr_space();
        let location = match (native, base) {
            (Some(native), Some(base)) => {
                if let Some(mut velocity) = velocity {
                    let result = native.relate(base, time);
                    let raw = result
                        .as_ref()
                        .map_or(SpaceVelocityFlags::EMPTY, |(_, velocity)| {
                            velocity.velocity_flags
                        });
                    let valid = OxrSpaceVelocityFlags(raw);
                    if let Ok((_, native)) = &result {
                        if valid.linear_valid() {
                            velocity.linear = native.linear_velocity.to_vec3();
                        }
                        if valid.angular_valid() {
                            velocity.angular = native.angular_velocity.to_vec3();
                        }
                    }
                    if let Some(mut flags) = velocity_flags {
                        *flags = valid;
                    }
                    if let Some(mut flags) = xr_velocity_flags {
                        flags.linear_valid = valid.linear_valid();
                        flags.angular_valid = valid.angular_valid();
                    }
                    result.ok().map(|(location, _)| location)
                } else {
                    native.locate(base, time).ok()
                }
            }
            _ => None,
        };
        *flags = OxrSpaceLocationFlags(
            location
                .as_ref()
                .map_or(SpaceLocationFlags::EMPTY, |location| {
                    location.location_flags
                }),
        );
        tracked.position_tracked = flags.pos_valid() && flags.pos_tracked();
        tracked.rotation_tracked = flags.rot_valid() && flags.rot_tracked();
        if let Some(location) = location {
            if flags.pos_valid() {
                transform.translation = location.pose.position.to_vec3();
            }
            if flags.rot_valid() {
                transform.rotation = location.pose.orientation.to_quat();
            }
        }
    }
}

/// Access to a retained native OpenXR space; another backend returns `None`.
pub trait OxrSpaceExt {
    /// Takes ownership of a native space, including its session and action guards.
    fn from_openxr_space(space: Space) -> Self;
    /// Borrows the native owner without manufacturing another owner for its handle.
    fn openxr_space(&self) -> Option<&Space>;
}

pub(crate) struct OxrSpaceOwner {
    /// Native child is destroyed before its optional parent guard.
    pub space: Space,
    pub _parent: Option<Arc<dyn Any + Send + Sync>>,
}

impl OxrSpaceExt for XrSpace {
    fn from_openxr_space(space: Space) -> Self {
        Self::new(OxrSpaceOwner {
            space,
            _parent: None,
        })
    }
    fn openxr_space(&self) -> Option<&Space> {
        self.downcast_ref::<OxrSpaceOwner>()
            .map(|owner| &owner.space)
    }
}

impl OxrSession {
    /// Creates a retained pose-action space for this session.
    pub fn create_action_space(
        &self,
        action: &Action<Posef>,
        subaction_path: Path,
        pose: Isometry3d,
    ) -> openxr::Result<XrSpace> {
        action
            .create_space(&self.0, subaction_path, pose.to_posef())
            .map(XrSpace::from_openxr_space)
    }

    /// Creates a retained reference space; unsupported reference types return the native error.
    pub fn create_reference_space(
        &self,
        kind: ReferenceSpaceType,
        pose: Isometry3d,
    ) -> openxr::Result<XrReferenceSpace> {
        self.0
            .create_reference_space(kind, pose.to_posef())
            .map(|space| XrReferenceSpace(XrSpace::from_openxr_space(space)))
    }
}

use std::ffi::c_void;
use std::ptr;

use bevy_app::{App, Plugin, PreUpdate, Startup};
use bevy_derive::{Deref, DerefMut};
use bevy_ecs::change_detection::DetectChangesMut as _;
use bevy_ecs::component::Component;
use bevy_ecs::entity::Entity;
use bevy_ecs::query::{Or, With};
use bevy_ecs::schedule::IntoScheduleConfigs as _;
use bevy_ecs::system::{Commands, Query, Res};
use bevy_ecs::world::World;
use bevy_log::{debug, error, warn};
use bevy_mod_xr::hands::{
    HandBone, HandSide, SpawnHandTracker, SpawnHandTrackerCommandExecutor, XrHandBoneRadius,
    spawn_hand_bones,
};
use bevy_mod_xr::hands::{LeftHand, RightHand, XrHandBoneEntities};
use bevy_mod_xr::session::{XrPreDestroySession, XrSessionCreated};
use bevy_mod_xr::spaces::{
    XrPrimaryReferenceSpace, XrReferenceSpace, XrSpaceLocationFlags, XrSpaceSyncSet,
    XrSpaceVelocityFlags, XrVelocity,
};
use bevy_transform::components::Transform;
use openxr::sys::{self, Handle as _, Result as XrResult};
use openxr::{SpaceLocationFlags, SpaceVelocityFlags};

use bevy_math::Vec3;

use crate::helper_traits::{ToTransform, ToVec3};
use crate::resources::OxrFrameState;
use crate::resources::Pipelined;
use crate::session::OxrSession;
use crate::spaces::{OxrSpaceExt, OxrSpaceLocationFlags, OxrSpaceVelocityFlags};
use crate::{openxr_session_available, openxr_session_running};

pub struct HandTrackingPlugin {
    /// Spawns one plain tracker per hand with every session.
    pub default_hands: bool,
}
impl Default for HandTrackingPlugin {
    fn default() -> Self {
        Self {
            default_hands: true,
        }
    }
}

impl Plugin for HandTrackingPlugin {
    fn build(&self, app: &mut App) {
        app.add_systems(
            PreUpdate,
            locate_hands
                .in_set(XrSpaceSyncSet)
                .run_if(openxr_session_running),
        );
        if self.default_hands {
            app.add_systems(XrPreDestroySession, clean_up_default_hands)
                .add_systems(XrSessionCreated, spawn_default_hands);
        }
        app.add_systems(Startup, set_spawn_executor.run_if(openxr_session_available));
    }
}

fn set_spawn_executor(mut cmds: Commands) {
    cmds.insert_resource(SpawnHandTrackerCommandExecutor(handle_tracker_spawn))
}

fn handle_tracker_spawn(world: &mut World, tracker: Entity, side: HandSide) {
    let Some(session) = world.get_resource_mut::<OxrSession>() else {
        error!("unable to get session while creating hand tracker");
        return;
    };
    debug!("spawning hand");
    let oxr_tracker = match session.create_hand_tracker(match side {
        HandSide::Left => openxr::HandEXT::LEFT,
        HandSide::Right => openxr::HandEXT::RIGHT,
    }) {
        Ok(t) => t,
        Err(XrResult::ERROR_EXTENSION_NOT_PRESENT) => {
            warn!("Handtracking Extension not loaded, Unable to create Handtracker!");
            return;
        }
        Err(err) => {
            warn!("Error while creating Handtracker: {err:?}");
            return;
        }
    };

    world
        .entity_mut(tracker)
        .insert(OxrHandTracker(oxr_tracker));
}

fn spawn_default_hands(mut cmds: Commands) {
    debug!("spawning default hands");
    let left_bones = spawn_hand_bones(&mut cmds, |_| {
        (
            DefaultHandBone,
            LeftHand,
            OxrSpaceLocationFlags(openxr::SpaceLocationFlags::default()),
        )
    });
    let right_bones = spawn_hand_bones(&mut cmds, |_| {
        (
            DefaultHandBone,
            RightHand,
            OxrSpaceLocationFlags(openxr::SpaceLocationFlags::default()),
        )
    });
    cmds.queue(SpawnHandTracker {
        joints: XrHandBoneEntities(left_bones),
        tracker_bundle: DefaultHandTracker,
        side: HandSide::Left,
    });
    cmds.queue(SpawnHandTracker {
        joints: XrHandBoneEntities(right_bones),
        tracker_bundle: DefaultHandTracker,
        side: HandSide::Right,
    });
}

#[derive(Component, Clone, Copy)]
pub struct DefaultHandTracker;
#[derive(Component, Clone, Copy)]
pub struct DefaultHandBone;

#[allow(clippy::type_complexity)]
fn clean_up_default_hands(
    mut cmds: Commands,
    query: Query<Entity, Or<(With<DefaultHandTracker>, With<DefaultHandBone>)>>,
) {
    for e in &query {
        debug!("removing default hand entity");
        cmds.entity(e).despawn();
    }
}

#[derive(Deref, DerefMut, Component)]
pub struct OxrHandTracker(pub openxr::HandTracker);

/// Data sources a hand tracker accepts, from `XR_EXT_hand_tracking_data_source`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OxrHandSources {
    /// Individually tracked joints, such as optical hand tracking.
    pub unobstructed: bool,
    /// Joints inferred from motion controller state.
    pub controller: bool,
}

/// One `XR_EXT_hand_tracking_data_source` source.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OxrHandSource {
    Unobstructed,
    Controller,
}

/// The source of a tracker's latest joints, `None` while no accepted source is active.
///
/// Only a tracker created by [`OxrHandTracker::with_sources`] may carry this component: the
/// runtime rejects the query on any other tracker.
#[derive(Component, Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct OxrHandDataSource(pub Option<OxrHandSource>);

/// The joint motion range requested from `XR_EXT_hand_joints_motion_range` for a tracker.
/// Ignored when the extension is not enabled.
#[derive(Component, Clone, Copy, Debug, PartialEq, Eq)]
pub enum OxrHandMotionRange {
    Unobstructed,
    ConformingToController,
}

/// A tracker's latest aim gesture state, from `XR_FB_hand_tracking_aim`. Insert it on a tracker
/// to request it; it stays at its default while the extension is disabled or the hand inactive.
#[derive(Component, Clone, Copy, Debug, PartialEq)]
pub struct OxrHandAim {
    /// Which signals are valid, the per-finger pinches and the system gestures.
    pub status: sys::HandTrackingAimFlagsFB,
    /// Aim pose in the tracker's reference space, meaningful while `status` has `VALID`.
    pub pose: Transform,
    /// Index, middle, ring and little finger against the thumb, 0 to 1.
    pub pinch_strengths: [f32; 4],
}

impl Default for OxrHandAim {
    fn default() -> Self {
        Self {
            status: sys::HandTrackingAimFlagsFB::EMPTY,
            pose: Transform::IDENTITY,
            pinch_strengths: [0.0; 4],
        }
    }
}

/// One collision capsule of a hand, as the runtime reports it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OxrHandCapsule {
    /// Ends of the capsule's axis. `XR_FB_hand_tracking_capsules` does not name their frame.
    pub points: [Vec3; 2],
    /// Zero for a capsule the runtime did not fill.
    pub radius: f32,
    /// Joint that drives the capsule.
    pub joint: openxr::HandJoint,
}

/// A tracker's latest collision capsules, from `XR_FB_hand_tracking_capsules`. Insert it on a
/// tracker to request them; `None` while the extension is disabled or the hand inactive.
#[derive(Component, Clone, Copy, Debug, Default, PartialEq)]
pub struct OxrHandCapsules(pub Option<[OxrHandCapsule; sys::HAND_TRACKING_CAPSULE_COUNT_FB]>);

/// The runtime's skinned hand mesh in its bind pose, from `XR_FB_hand_tracking_mesh`.
///
/// Joint arrays are indexed by [`openxr::HandJoint`]; vertex arrays share one length.
#[derive(Clone, Debug, Default)]
pub struct OxrHandMesh {
    pub joint_bind_poses: Vec<openxr::Posef>,
    pub joint_radii: Vec<f32>,
    pub joint_parents: Vec<openxr::HandJoint>,
    pub positions: Vec<openxr::Vector3f>,
    pub normals: Vec<openxr::Vector3f>,
    pub uvs: Vec<openxr::Vector2f>,
    pub blend_indices: Vec<sys::Vector4sFB>,
    pub blend_weights: Vec<openxr::Vector4f>,
    /// Triangle list.
    pub indices: Vec<i16>,
}

impl OxrHandTracker {
    /// Creates a tracker that reads only the accepted `sources`. Insert [`OxrHandDataSource`]
    /// beside it to receive the source of each frame's joints.
    ///
    /// # Errors
    ///
    /// Returns `ERROR_EXTENSION_NOT_PRESENT` unless `XR_EXT_hand_tracking` and
    /// `XR_EXT_hand_tracking_data_source` are enabled, `ERROR_VALIDATION_FAILURE` for no accepted
    /// source, and any runtime failure.
    pub fn with_sources(
        session: &OxrSession,
        side: HandSide,
        sources: OxrHandSources,
    ) -> openxr::Result<Self> {
        let extensions = session.instance().exts();
        let (Some(functions), Some(_)) = (
            extensions.ext_hand_tracking.as_ref(),
            extensions.ext_hand_tracking_data_source.as_ref(),
        ) else {
            return Err(XrResult::ERROR_EXTENSION_NOT_PRESENT);
        };
        let mut requested = [sys::HandTrackingDataSourceEXT::UNOBSTRUCTED; 2];
        let mut count = 0;
        for (accepted, source) in [
            (
                sources.unobstructed,
                sys::HandTrackingDataSourceEXT::UNOBSTRUCTED,
            ),
            (
                sources.controller,
                sys::HandTrackingDataSourceEXT::CONTROLLER,
            ),
        ] {
            if accepted {
                requested[count as usize] = source;
                count += 1;
            }
        }
        let source_info = sys::HandTrackingDataSourceInfoEXT {
            ty: sys::HandTrackingDataSourceInfoEXT::TYPE,
            next: ptr::null(),
            requested_data_source_count: count,
            requested_data_sources: requested.as_mut_ptr(),
        };
        let info = sys::HandTrackerCreateInfoEXT {
            ty: sys::HandTrackerCreateInfoEXT::TYPE,
            next: (&raw const source_info).cast(),
            hand: match side {
                HandSide::Left => openxr::HandEXT::LEFT,
                HandSide::Right => openxr::HandEXT::RIGHT,
            },
            hand_joint_set: sys::HandJointSetEXT::DEFAULT,
        };
        let mut handle = sys::HandTrackerEXT::NULL;
        // SAFETY: the session is live and the create chain outlives the call.
        status(unsafe { (functions.create_hand_tracker)(session.as_raw(), &info, &mut handle) })?;
        // SAFETY: the runtime returned `handle` for this session.
        let tracker = unsafe { openxr::HandTracker::from_raw(session, handle) };
        Ok(Self(tracker))
    }

    /// Reads the runtime's hand mesh for this tracker's hand.
    ///
    /// # Errors
    ///
    /// Returns `ERROR_EXTENSION_NOT_PRESENT` unless `XR_FB_hand_tracking_mesh` is enabled, and
    /// any runtime failure.
    pub fn mesh(&self, session: &OxrSession) -> openxr::Result<OxrHandMesh> {
        let Some(functions) = session.instance().exts().fb_hand_tracking_mesh.as_ref() else {
            return Err(XrResult::ERROR_EXTENSION_NOT_PRESENT);
        };
        let mut output = sys::HandTrackingMeshFB {
            ty: sys::HandTrackingMeshFB::TYPE,
            next: ptr::null_mut(),
            joint_capacity_input: 0,
            joint_count_output: 0,
            joint_bind_poses: ptr::null_mut(),
            joint_radii: ptr::null_mut(),
            joint_parents: ptr::null_mut(),
            vertex_capacity_input: 0,
            vertex_count_output: 0,
            vertex_positions: ptr::null_mut(),
            vertex_normals: ptr::null_mut(),
            vertex_u_vs: ptr::null_mut(),
            vertex_blend_indices: ptr::null_mut(),
            vertex_blend_weights: ptr::null_mut(),
            index_capacity_input: 0,
            index_count_output: 0,
            indices: ptr::null_mut(),
        };
        // SAFETY: zero capacities request the counts alone.
        status(unsafe { (functions.get_hand_mesh)(self.as_raw(), &mut output) })?;
        let (joints, vertices, indices) = (
            output.joint_count_output as usize,
            output.vertex_count_output as usize,
            output.index_count_output as usize,
        );
        let mut mesh = OxrHandMesh {
            joint_bind_poses: vec![openxr::Posef::IDENTITY; joints],
            joint_radii: vec![0.0; joints],
            joint_parents: vec![openxr::HandJoint::PALM; joints],
            positions: vec![openxr::Vector3f::default(); vertices],
            normals: vec![openxr::Vector3f::default(); vertices],
            uvs: vec![openxr::Vector2f::default(); vertices],
            blend_indices: vec![sys::Vector4sFB::default(); vertices],
            blend_weights: vec![openxr::Vector4f::default(); vertices],
            indices: vec![0; indices],
        };
        output.joint_capacity_input = output.joint_count_output;
        output.vertex_capacity_input = output.vertex_count_output;
        output.index_capacity_input = output.index_count_output;
        output.joint_bind_poses = mesh.joint_bind_poses.as_mut_ptr();
        output.joint_radii = mesh.joint_radii.as_mut_ptr();
        output.joint_parents = mesh.joint_parents.as_mut_ptr();
        output.vertex_positions = mesh.positions.as_mut_ptr();
        output.vertex_normals = mesh.normals.as_mut_ptr();
        output.vertex_u_vs = mesh.uvs.as_mut_ptr();
        output.vertex_blend_indices = mesh.blend_indices.as_mut_ptr();
        output.vertex_blend_weights = mesh.blend_weights.as_mut_ptr();
        output.indices = mesh.indices.as_mut_ptr();
        // SAFETY: every array holds the capacity declared beside it.
        status(unsafe { (functions.get_hand_mesh)(self.as_raw(), &mut output) })?;
        if output.joint_count_output as usize != joints
            || output.vertex_count_output as usize != vertices
            || output.index_count_output as usize != indices
        {
            return Err(XrResult::ERROR_RUNTIME_FAILURE);
        }
        Ok(mesh)
    }
}

/// Asks the runtime to track hands and controllers at once, from
/// `XR_META_simultaneous_hands_and_controllers`.
///
/// # Errors
///
/// Returns `ERROR_EXTENSION_NOT_PRESENT` unless the extension is enabled,
/// `ERROR_FEATURE_UNSUPPORTED` when the system cannot do it, and any runtime failure.
pub fn resume_simultaneous_hands_and_controllers(session: &OxrSession) -> openxr::Result<()> {
    let Some(functions) = session
        .instance()
        .exts()
        .meta_simultaneous_hands_and_controllers
        .as_ref()
    else {
        return Err(XrResult::ERROR_EXTENSION_NOT_PRESENT);
    };
    let info = sys::SimultaneousHandsAndControllersTrackingResumeInfoMETA {
        ty: sys::SimultaneousHandsAndControllersTrackingResumeInfoMETA::TYPE,
        next: ptr::null(),
    };
    // SAFETY: the session is live and `info` outlives the call.
    status(unsafe {
        (functions.resume_simultaneous_hands_and_controllers_tracking)(session.as_raw(), &info)
    })
}

fn status(result: XrResult) -> openxr::Result<()> {
    if result.into_raw() >= 0 {
        Ok(())
    } else {
        Err(result)
    }
}

struct JointQuery {
    velocities: bool,
    source: bool,
    aim: bool,
    capsules: bool,
    range: Option<OxrHandMotionRange>,
}

struct LocatedJoints {
    /// Absent while the tracker is inactive.
    joints: Option<(
        openxr::HandJointLocations,
        Option<openxr::HandJointVelocities>,
    )>,
    source: Option<OxrHandSource>,
    aim: OxrHandAim,
    capsules: OxrHandCapsules,
}

fn locate_joints(
    session: &OxrSession,
    space: &openxr::Space,
    tracker: &openxr::HandTracker,
    time: openxr::Time,
    query: &JointQuery,
) -> openxr::Result<LocatedJoints> {
    let extensions = session.instance().exts();
    let Some(functions) = extensions.ext_hand_tracking.as_ref() else {
        return Err(XrResult::ERROR_EXTENSION_NOT_PRESENT);
    };
    let range = query
        .range
        .filter(|_| extensions.ext_hand_joints_motion_range.is_some())
        .map(|range| sys::HandJointsMotionRangeInfoEXT {
            ty: sys::HandJointsMotionRangeInfoEXT::TYPE,
            next: ptr::null(),
            hand_joints_motion_range: match range {
                OxrHandMotionRange::Unobstructed => sys::HandJointsMotionRangeEXT::UNOBSTRUCTED,
                OxrHandMotionRange::ConformingToController => {
                    sys::HandJointsMotionRangeEXT::CONFORMING_TO_CONTROLLER
                }
            },
        });
    let info = sys::HandJointsLocateInfoEXT {
        ty: sys::HandJointsLocateInfoEXT::TYPE,
        next: range
            .as_ref()
            .map_or(ptr::null(), |range| ptr::from_ref(range).cast()),
        base_space: space.as_raw(),
        time,
    };
    let mut joints = [openxr::HandJointLocation::default(); openxr::HAND_JOINT_COUNT];
    let mut velocities = [openxr::HandJointVelocity::default(); openxr::HAND_JOINT_COUNT];
    let mut source = sys::HandTrackingDataSourceStateEXT {
        ty: sys::HandTrackingDataSourceStateEXT::TYPE,
        next: ptr::null_mut(),
        is_active: sys::FALSE,
        data_source: sys::HandTrackingDataSourceEXT::UNOBSTRUCTED,
    };
    let mut velocity_output = sys::HandJointVelocitiesEXT {
        ty: sys::HandJointVelocitiesEXT::TYPE,
        next: ptr::null_mut(),
        joint_count: openxr::HAND_JOINT_COUNT as u32,
        joint_velocities: velocities.as_mut_ptr(),
    };
    let mut aim = sys::HandTrackingAimStateFB {
        ty: sys::HandTrackingAimStateFB::TYPE,
        next: ptr::null_mut(),
        status: sys::HandTrackingAimFlagsFB::EMPTY,
        aim_pose: openxr::Posef::IDENTITY,
        pinch_strength_index: 0.0,
        pinch_strength_middle: 0.0,
        pinch_strength_ring: 0.0,
        pinch_strength_little: 0.0,
    };
    let mut capsules = sys::HandTrackingCapsulesStateFB {
        ty: sys::HandTrackingCapsulesStateFB::TYPE,
        next: ptr::null_mut(),
        capsules: [sys::HandCapsuleFB {
            points: [openxr::Vector3f::default(); sys::HAND_TRACKING_CAPSULE_POINT_COUNT_FB],
            radius: 0.0,
            joint: openxr::HandJoint::PALM,
        }; sys::HAND_TRACKING_CAPSULE_COUNT_FB],
    };
    let wants_aim = query.aim && extensions.fb_hand_tracking_aim.is_some();
    let wants_capsules = query.capsules && extensions.fb_hand_tracking_capsules.is_some();
    let mut next: *mut c_void = ptr::null_mut();
    if query.source {
        next = (&raw mut source).cast();
    }
    if wants_aim {
        aim.next = next;
        next = (&raw mut aim).cast();
    }
    if wants_capsules {
        capsules.next = next;
        next = (&raw mut capsules).cast();
    }
    if query.velocities {
        velocity_output.next = next;
        next = (&raw mut velocity_output).cast();
    }
    let mut output = sys::HandJointLocationsEXT {
        ty: sys::HandJointLocationsEXT::TYPE,
        next,
        is_active: sys::FALSE,
        joint_count: openxr::HAND_JOINT_COUNT as u32,
        joint_locations: joints.as_mut_ptr(),
    };
    // SAFETY: the tracker and space belong to the live session; the chains and joint arrays
    // outlive the call and hold the declared joint count.
    status(unsafe { (functions.locate_hand_joints)(tracker.as_raw(), &info, &mut output) })?;
    let active = bool::from(output.is_active);
    Ok(LocatedJoints {
        aim: if wants_aim && active {
            OxrHandAim {
                status: aim.status,
                pose: aim.aim_pose.to_transform(),
                pinch_strengths: [
                    aim.pinch_strength_index,
                    aim.pinch_strength_middle,
                    aim.pinch_strength_ring,
                    aim.pinch_strength_little,
                ],
            }
        } else {
            OxrHandAim::default()
        },
        capsules: OxrHandCapsules((wants_capsules && active).then(|| {
            capsules.capsules.map(|capsule| OxrHandCapsule {
                points: capsule.points.map(|point| point.to_vec3()),
                radius: capsule.radius,
                joint: capsule.joint,
            })
        })),
        joints: active.then(|| (joints, query.velocities.then_some(velocities))),
        source: (query.source && bool::from(source.is_active)).then(|| {
            if source.data_source == sys::HandTrackingDataSourceEXT::CONTROLLER {
                OxrHandSource::Controller
            } else {
                OxrHandSource::Unobstructed
            }
        }),
    })
}

fn locate_hands(
    default_ref_space: Res<XrPrimaryReferenceSpace>,
    frame_state: Res<OxrFrameState>,
    session: Res<OxrSession>,
    mut tracker_query: Query<(
        &OxrHandTracker,
        Option<&XrReferenceSpace>,
        &XrHandBoneEntities,
        Option<&OxrHandMotionRange>,
        Option<&mut OxrHandDataSource>,
        Option<&mut OxrHandAim>,
        Option<&mut OxrHandCapsules>,
    )>,
    mut bone_query: Query<(
        &HandBone,
        &mut XrHandBoneRadius,
        &mut Transform,
        Option<&mut XrVelocity>,
        &mut OxrSpaceLocationFlags,
        &mut XrSpaceLocationFlags,
        Option<&mut OxrSpaceVelocityFlags>,
        Option<&mut XrSpaceVelocityFlags>,
    )>,
    pipelined: Option<Res<Pipelined>>,
) {
    for (tracker, ref_space, hand_entities, range, mut data_source, mut aim, mut capsules) in
        &mut tracker_query
    {
        let wants_velocities = hand_entities
            .0
            .iter()
            .filter_map(|e| bone_query.get(*e).ok())
            .any(|v| v.3.is_some());
        let time = if pipelined.is_some() {
            openxr::Time::from_nanos(
                frame_state.predicted_display_time.as_nanos()
                    + frame_state.predicted_display_period.as_nanos(),
            )
        } else {
            frame_state.predicted_display_time
        };
        let ref_space = ref_space.map(|v| &v.0).unwrap_or(&default_ref_space.0);
        let mut clear_flags = || {
            for e in hand_entities.0.iter() {
                let Ok((_, _, _, _, mut flags, mut xr_flags, vel_flags, xr_vel_flags)) =
                    bone_query.get_mut(*e)
                else {
                    continue;
                };
                flags.0 = SpaceLocationFlags::EMPTY;
                if let Some(mut flags) = vel_flags {
                    flags.0 = SpaceVelocityFlags::EMPTY;
                }
                xr_flags.position_tracked = false;
                xr_flags.rotation_tracked = false;
                if let Some(mut flags) = xr_vel_flags {
                    flags.linear_valid = false;
                    flags.angular_valid = false;
                }
            }
        };
        let query = JointQuery {
            velocities: wants_velocities,
            source: data_source.is_some(),
            aim: aim.is_some(),
            capsules: capsules.is_some(),
            range: range.copied(),
        };
        let located = ref_space
            .openxr_space()
            .ok_or(XrResult::ERROR_HANDLE_INVALID)
            .and_then(|space| locate_joints(&session, space, tracker, time, &query));
        let source = located.as_ref().ok().and_then(|located| located.source);
        if let Some(data_source) = data_source.as_mut()
            && data_source.0 != source
        {
            data_source.0 = source;
        }
        if let Some(aim) = aim.as_mut() {
            aim.set_if_neq(
                located
                    .as_ref()
                    .map_or_else(|_| OxrHandAim::default(), |hand| hand.aim),
            );
        }
        if let Some(capsules) = capsules.as_mut() {
            capsules.set_if_neq(
                located
                    .as_ref()
                    .map_or_else(|_| OxrHandCapsules::default(), |hand| hand.capsules),
            );
        }
        let (joints, vels) = match located.map(|located| located.joints) {
            Ok(Some(joints)) => joints,
            Ok(None) => {
                clear_flags();
                continue;
            }
            Err(XrResult::ERROR_EXTENSION_NOT_PRESENT) => {
                error!("HandTracking Extension not loaded");
                clear_flags();
                continue;
            }
            Err(err) => {
                warn!("Error while locating hand joints: {err:?}");
                clear_flags();
                continue;
            }
        };
        let bone_entities = match bone_query.get_many_mut(hand_entities.0) {
            Ok(v) => v,
            Err(err) => {
                warn!("unable to get entities, {}", err);
                continue;
            }
        };
        for (
            bone,
            mut bone_radius,
            mut transform,
            velocity,
            mut location_flags,
            mut xr_location_flags,
            velocity_flags,
            xr_velocity_flags,
        ) in bone_entities
        {
            let joint = joints[*bone as usize];
            if let Some(mut velocity) = velocity {
                let Some(vels) = vels.as_ref() else {
                    error!(
                        "somehow got a hand bone with an XrVelocity component, but there are no velocities"
                    );
                    continue;
                };
                let Some(mut vel_flags) = velocity_flags else {
                    error!(
                        "somehow got a hand bone with an XrVelocity component, but without velocity flags"
                    );
                    continue;
                };
                let Some(mut xr_vel_flags) = xr_velocity_flags else {
                    error!(
                        "somehow got a hand bone with an XrVelocity component, but without velocity flags"
                    );
                    continue;
                };
                let vel = vels[*bone as usize];
                let flags = OxrSpaceVelocityFlags(vel.velocity_flags);
                if flags.linear_valid() {
                    velocity.linear = vel.linear_velocity.to_vec3();
                }
                if flags.angular_valid() {
                    velocity.angular = vel.angular_velocity.to_vec3();
                }
                xr_vel_flags.linear_valid = flags.linear_valid();
                xr_vel_flags.angular_valid = flags.angular_valid();
                *vel_flags = flags;
            }

            **bone_radius = joint.radius;
            let flags = OxrSpaceLocationFlags(joint.location_flags);
            if flags.pos_valid() {
                transform.translation.x = joint.pose.position.x;
                transform.translation.y = joint.pose.position.y;
                transform.translation.z = joint.pose.position.z;
            }

            if flags.rot_valid() {
                transform.rotation.x = joint.pose.orientation.x;
                transform.rotation.y = joint.pose.orientation.y;
                transform.rotation.z = joint.pose.orientation.z;
                transform.rotation.w = joint.pose.orientation.w;
            }
            xr_location_flags.position_tracked = flags.pos_valid() && flags.pos_tracked();
            xr_location_flags.rotation_tracked = flags.rot_valid() && flags.rot_tracked();
            *location_flags = flags;
        }
    }
}

use bevy_camera::visibility::Visibility;
use bevy_derive::{Deref, DerefMut};
use bevy_ecs::{component::Component, resource::Resource, schedule::SystemSet};
use bevy_math::Vec3;
#[cfg(feature = "reflect")]
use bevy_reflect::Reflect;
use bevy_render::{
    RenderApp, extract_component::ExtractComponent, extract_resource::ExtractResource,
};
use bevy_transform::components::Transform;
use std::{
    any::Any,
    fmt,
    hash::{Hash, Hasher},
    sync::Arc,
};

use crate::session::XrTracker;

#[derive(SystemSet, Hash, Debug, Clone, Copy, PartialEq, Eq)]
pub struct XrSpaceSyncSet;

/// A backend-owned tracking space retained across extraction and session teardown.
/// Clones share the native owner, so removal cannot invalidate extracted copies.
#[derive(Component, Clone, ExtractComponent)]
#[extract_app(RenderApp)]
#[require(XrSpaceLocationFlags, Transform, Visibility, XrTracker)]
pub struct XrSpace(Arc<dyn Any + Send + Sync>);

#[derive(Component, Clone, Copy, Debug, ExtractComponent, Default)]
#[cfg_attr(feature = "reflect", derive(Reflect))]
#[extract_app(RenderApp)]
#[require(XrSpaceVelocityFlags)]
pub struct XrVelocity {
    /// Velocity of a space relative to it's reference space
    pub linear: Vec3,
    /// Angular Velocity of a space relative to it's reference space
    /// the direction of the vector is parrelel to the axis of rotation,
    /// the magnitude is the relative angular speed in radians per second
    /// the vector follows the right-hand rule for torque/rotation
    pub angular: Vec3,
}
impl XrVelocity {
    pub const fn new() -> XrVelocity {
        XrVelocity {
            linear: Vec3::ZERO,
            angular: Vec3::ZERO,
        }
    }
}

#[repr(transparent)]
#[derive(Clone, Hash, PartialEq, Eq, Debug, Component, Deref, DerefMut, ExtractComponent)]
#[extract_app(RenderApp)]
pub struct XrReferenceSpace(pub XrSpace);

#[repr(transparent)]
#[derive(Clone, Hash, PartialEq, Eq, Debug, Resource, Deref, DerefMut, ExtractResource)]
#[extract_app(RenderApp)]
pub struct XrPrimaryReferenceSpace(pub XrReferenceSpace);

#[derive(Clone, Copy, Hash, PartialEq, Eq, Debug, Component, ExtractComponent, Default)]
#[cfg_attr(feature = "reflect", derive(Reflect))]
#[extract_app(RenderApp)]
pub struct XrSpaceLocationFlags {
    pub position_tracked: bool,
    pub rotation_tracked: bool,
}

#[derive(Clone, Copy, Hash, PartialEq, Eq, Debug, Component, ExtractComponent, Default)]
#[cfg_attr(feature = "reflect", derive(Reflect))]
#[extract_app(RenderApp)]
pub struct XrSpaceVelocityFlags {
    pub linear_valid: bool,
    pub angular_valid: bool,
}

impl XrSpace {
    /// Takes ownership of a native backend space. Its destructor releases the native handle.
    pub fn new<T: Any + Send + Sync>(owner: T) -> Self {
        Self(Arc::new(owner))
    }

    /// Borrows the native owner for the matching backend; another backend returns `None`.
    pub fn downcast_ref<T: Any>(&self) -> Option<&T> {
        self.0.downcast_ref()
    }
}

impl PartialEq for XrSpace {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}

impl Eq for XrSpace {}

impl Hash for XrSpace {
    fn hash<H: Hasher>(&self, state: &mut H) {
        Arc::as_ptr(&self.0).cast::<()>().hash(state);
    }
}

impl fmt::Debug for XrSpace {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("XrSpace")
            .field(&Arc::as_ptr(&self.0))
            .finish()
    }
}

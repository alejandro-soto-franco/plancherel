//! Type identity checks for the compatibility facade.
#[test]
fn old_and_new_descriptors_are_identical_types() {
    let old = gpufft::Shape::D1(32);
    let new: plancherel::Shape = old;
    let old_again: gpufft::Shape = new;
    assert!(matches!(old_again, gpufft::Shape::D1(32)));
    let direction: plancherel::Direction = gpufft::Direction::Inverse;
    assert!(matches!(direction, plancherel::Direction::Inverse));
}

#[cfg(feature = "vulkan")]
#[test]
fn vulkan_types_are_identical() {
    assert_eq!(
        std::any::TypeId::of::<gpufft::vulkan::VulkanDevice>(),
        std::any::TypeId::of::<plancherel::vulkan::VulkanDevice>()
    );
}

#[cfg(feature = "cuda")]
#[test]
fn cuda_types_are_identical() {
    assert_eq!(
        std::any::TypeId::of::<gpufft::cuda::CudaDevice>(),
        std::any::TypeId::of::<plancherel::cuda::CudaDevice>()
    );
}

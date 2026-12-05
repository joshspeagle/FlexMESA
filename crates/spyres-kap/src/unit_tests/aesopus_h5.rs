use crate::aesopus_h5::{
    aesopus_source_exists, load_aesopus_hdf5_bytes, resolve_aesopus_data,
};

#[test]
fn test_aesopus_h5_rejects_corrupt_or_missing_sources() {
    assert!(aesopus_source_exists("AESOPUS_AGSS09.h5"));
    assert!(!aesopus_source_exists(""));
    assert!(!aesopus_source_exists("AESOPUS_DOES_NOT_EXIST_XYZ.h5"));
    assert!(!aesopus_source_exists("/nonexistent/AESOPUS_AGSS09.h5"));
    assert!(resolve_aesopus_data("AESOPUS_DOES_NOT_EXIST_XYZ.h5").is_err());
    assert!(load_aesopus_hdf5_bytes(b"not an hdf5 payload").is_err());
}

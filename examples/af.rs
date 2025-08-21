use arrayfire::{get_version, info};

fn main() {
    // get_version returns (major, minor, patch)
    let (maj, min, pat) = get_version();
    println!("Linked ArrayFire version: {}.{}.{}", maj, min, pat);

    // info() will print full build & device information, including the same version
    info();
}
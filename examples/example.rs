use arrayfire::{Dim4, randu, print_gen, row, col, slice, set_backend, Backend};

// Import RayBNN
use arrayfire;
use raybnn;

fn main() {
    // 1) 让 ArrayFire 走 CPU（或 CUDA / OPENCL）
    set_backend(Backend::CPU);

    // 2) 生成随机 3-D 张量：shape = (2, 3, 5)
    let dims = Dim4::new(&[2, 3, 5, 1]);
    let a = randu::<f32>(dims);
    print_gen("a", &a, Some(6));            // 类似 numpy print

    // 3) 做相同的索引操作：row 1 → col 0 → slice 3
    let mut b = row(&a, 1);
    b = col(&b, 0);
    b = slice(&b, 3);
    print_gen("b", &b, Some(6));
}

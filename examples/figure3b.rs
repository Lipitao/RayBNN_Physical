/*
Plot Figure 3b


Generated files
./info_*.csv          Information about the training time and number of parameters
./test_act_*.csv      Actual test results
./test_pred_*.csv     Predicted test results

*/

extern crate arrayfire;
extern crate raybnn;
use std::collections::HashMap;
use nohash_hasher;

const BACK_END: arrayfire::Backend = arrayfire::Backend::CUDA;
const DEVICE: i32 = 0;

// TEST after training；False if only training
const DO_TEST_EVAL: bool = true;

use raybnn::physics::update_f32::add_neuron_option_type;
use raybnn::physics::initial_f32::create_spaced_input_neuron_on_sphere;
use raybnn::physics::initial_f32::create_input_neurons_from_csv;

#[allow(unused_must_use)]
fn main() {
    //Set CUDA and GPU Device 0
    arrayfire::set_backend(BACK_END);
    arrayfire::set_device(DEVICE);
    arrayfire::set_seed(1232);

    arrayfire::sync(DEVICE);
    arrayfire::device_gc();
    arrayfire::sync(DEVICE);

    //Set Parameters

    let conn_vec: Vec<u64> = vec![4];
    let neuron_size_vec: Vec<u64> = vec![5];
    let arg_input_vec: Vec<u64> = vec![2];

    let dir_path = "/tmp/".to_string();

    //Set More Neural Network Parameters
    let max_input_size: u64 = 2;
    let mut input_size: u64 = 2;

    let max_output_size: u64 = 1;
    let output_size: u64 = 1;

    let max_neuron_size: u64 = 700;

    let mut batch_size: u64 = 100;
    let mut traj_size = 20;

    let mut proc_num = 5;

    let train_size: u64 = 60000;
    let test_size: u64 = 10000;

    let temp_dims = arrayfire::Dim4::new(&[1, 1, 1, 1]);

    // ==========================================
    // =============== TEST CSV =================
    // ==========================================
    let path = "/home/joseph/Desktop/raybnn/clean_neuron_xyz_random.csv";
    let pts = create_input_neurons_from_csv(path, 1.0, false);
    println!("from CSV dims = {:?}", pts.dims()); // expect [N, 3, 1, 1]
    // ==========================================
    // ============ END TEST ====================
    // ==========================================

    //Create Start Neural Network
    println!("Creating Network");

    let mut arch_search = raybnn::interface::automatic_f32::create_start_archtecture(
        input_size,
        max_input_size,
        output_size,
        max_output_size,
        max_neuron_size,
        batch_size,
        traj_size,
        &dir_path,
    );

    arch_search.neural_network.netdata.proc_num = proc_num;

    //Load dataset
    println!("Load Dataset");

    let TOTAL_RSSI_TESTX = raybnn::export::dataloader_f32::file_to_hash_cpu(
        "./test_data/XOR_TESTX.dat",
        max_input_size,
        batch_size * traj_size,
    );

    let RSSI_TESTY = raybnn::export::dataloader_f32::file_to_hash_cpu(
        "./test_data/XOR_TESTY_cls.dat",
        output_size,
        batch_size * traj_size,
    );
    arrayfire::sync(DEVICE);

    let mut RSSI_TESTX = TOTAL_RSSI_TESTX.clone();

    let TOTAL_RSSI_TRAINX = raybnn::export::dataloader_f32::file_to_hash_cpu(
        "./test_data/XOR_TRAINX.dat",
        max_input_size,
        batch_size * traj_size,
    );

    let RSSI_TRAINY = raybnn::export::dataloader_f32::file_to_hash_cpu(
        "./test_data/XOR_TRAINY_cls.dat",
        output_size,
        batch_size * traj_size,
    );
    arrayfire::sync(DEVICE);

    let mut RSSI_TRAINX = TOTAL_RSSI_TRAINX.clone();

    //Transfer Learning Training Loop
    println!("Transfer Learning Training Loop");

    let mut prev_target_neuron_size = 0;

    for ii in 0..arg_input_vec.len() {
        RSSI_TRAINX = TOTAL_RSSI_TRAINX.clone();
        RSSI_TESTX = TOTAL_RSSI_TESTX.clone();

        println!(
            "initial hidden before add: {}",
            arch_search.neural_network.neuron_idx.dims()[0] - input_size - output_size
        );

        arch_search.neural_network.neuron_pos = arrayfire::rows(
            &arch_search.neural_network.neuron_pos,
            input_size as i64,
            (arch_search.neural_network.neuron_pos.dims()[0] - 1) as i64,
        );

        input_size = arg_input_vec[ii].clone();
        arch_search.neural_network.netdata.input_size = input_size;

        let mut WRowIdxCOO =
            raybnn::graph::large_sparse_i32::CSR_to_COO(&arch_search.neural_network.WRowIdxCSR);

        arch_search.neural_network.netdata.neuron_std = 0.001;
        arch_search.neural_network.netdata.con_rad =
            (arch_search.neural_network.netdata.sphere_rad / (proc_num as f32)) * 2.0;

        // Generate input neurons (1D spaced on sphere)
        let input_neurons = raybnn::physics::initial_f32::create_spaced_input_neuron_on_sphere_1D(
            arch_search.neural_network.netdata.sphere_rad + 0.2,
            input_size,
        );
        

        let n = pts.dims().get()[0] as usize;
        let mut host = vec![0f32; n * 3];
        pts.host(&mut host);

        // println!("First 10 points from CSV:");
        // for i in 0..n.min(10) {
        //     let x = host[i];
        //     let y = host[i + n];
        //     let z = host[i + 2 * n];
        //     println!("{:>4}: [{:.6}, {:.6}, {:.6}]", i, x, y, z);
        // }

        arch_search.neural_network.neuron_pos =
            arrayfire::join(0, &input_neurons, &arch_search.neural_network.neuron_pos);

        //
        // === Custom hidden neuron positions from CSV (互斥 + 限制数量) ===
        {
            let nn = &mut arch_search.neural_network;

            let in_sz  = nn.netdata.input_size as i32;   // 例如 2
            let out_sz = nn.netdata.output_size as i32;  // 例如 1
            let target_hidden: i32 = 5;                  // ← 你要的 hidden 个数（也可从配置取）

            // 1) 取当前 inputs / outputs（按激活顺序）
            let total_old = nn.neuron_pos.dims().get()[0] as i32;
            let input_rows  = arrayfire::rows(&nn.neuron_pos, 0, (in_sz - 1) as i64);
            let output_rows = arrayfire::rows(&nn.neuron_pos, (total_old - out_sz) as i64, (total_old - 1) as i64);

            // 2) 主机侧做“坐标去重”：避开 inputs 与 outputs
            let n_pts = pts.dims().get()[0] as usize; // CSV 行数
            let mut used = vec![false; n_pts];

            // 拷 CSV
            let mut pts_host = vec![0f32; n_pts * 3];
            pts.host(&mut pts_host);

            // 拷 inputs
            let in_rows = in_sz as usize;
            let mut in_host = vec![0f32; in_rows * 3];
            if in_rows > 0 { input_rows.host(&mut in_host); }

            // 拷 outputs
            let out_rows = out_sz as usize;
            let mut out_host = vec![0f32; out_rows * 3];
            if out_rows > 0 { output_rows.host(&mut out_host); }

            let eps = 1e-4f32;
            let mut exists_in = |x: f32, y: f32, z: f32, tbl: &Vec<f32>, rows: usize| -> bool {
                if rows == 0 { return false; }
                for r in 0..rows {
                    let tx = tbl[r + 0*rows];
                    let ty = tbl[r + 1*rows];
                    let tz = tbl[r + 2*rows];
                    if (x - tx).abs() <= eps && (y - ty).abs() <= eps && (z - tz).abs() <= eps { return true; }
                }
                false
            };
            for i in 0..n_pts {
                let px = pts_host[i + 0*n_pts];
                let py = pts_host[i + 1*n_pts];
                let pz = pts_host[i + 2*n_pts];
                if exists_in(px, py, pz, &in_host, in_rows) || exists_in(px, py, pz, &out_host, out_rows) {
                    used[i] = true;
                }
            }

            // 3) 选择“未被占用”的 CSV 作为 hidden 索引，并限制到 target_hidden 个
            let mut hidden_idx_host: Vec<i32> = Vec::new();
            for i in 0..(n_pts as i32) {
                if !used[i as usize] { hidden_idx_host.push(i); }
                if hidden_idx_host.len() as i32 == target_hidden { break; }
            }
            assert!(hidden_idx_host.len() as i32 == target_hidden, "CSV 可用点不足以组成 {target_hidden} 个 hidden");

            let hidden_idx = arrayfire::Array::new(
                &hidden_idx_host,
                arrayfire::Dim4::new(&[hidden_idx_host.len() as u64, 1, 1, 1])
            );
            let my_hidden = arrayfire::lookup(&pts, &hidden_idx, 0); // [target_hidden, 3]

            // 4) 重新拼装 neuron_pos = [inputs; my_hidden; outputs]
            let tmp = arrayfire::join(0, &input_rows, &my_hidden);
            nn.neuron_pos = arrayfire::join(0, &tmp, &output_rows);

            // 5) 同步重建 neuron_idx = 0..active_sz-1（与上面的新顺序一致）
            let active_sz = in_sz + target_hidden + out_sz; // 例如 2+5+1=8
            let idx_host: Vec<i32> = (0..active_sz).collect();
            nn.neuron_idx = arrayfire::Array::new(&idx_host, arrayfire::Dim4::new(&[active_sz as u64, 1, 1, 1]));

            println!("(fix) hidden_size(after limit) = {}", target_hidden);
        }
        // === End custom hidden block ===
        
        // === DEBUG: 实际被激活使用的 Hidden（基于 neuron_idx 的顺序） ===
        {
            let nn = &arch_search.neural_network;

            let active_sz = nn.neuron_idx.dims().get()[0] as i64;
            let in_sz     = nn.netdata.input_size as i64;
            let out_sz    = nn.netdata.output_size as i64;

            // 若你上面已定义了 pos_ordered，可复用；否则这一行会重新生成
            let pos_ordered = arrayfire::lookup(&nn.neuron_pos, &nn.neuron_idx, 0);

            // Hidden 段在“激活顺序”里的区间：[in_sz, active_sz - out_sz - 1]
            let hid_lo = in_sz;
            let hid_hi = active_sz - out_sz - 1;

            if hid_hi >= hid_lo {
                let hid_pos = arrayfire::rows(&pos_ordered, hid_lo, hid_hi);
                println!("(USED) hidden_size = {}, indices = [{}..={}]", hid_hi - hid_lo + 1, hid_lo, hid_hi);
                arrayfire::print(&hid_pos);

                // （可选）把这些 Hidden 映射回 CSV 的行号（便于核对）
                let rows = hid_pos.dims().get()[0] as usize;
                let cols = hid_pos.dims().get()[1] as usize;

                let mut hid_host = vec![0f32; rows * cols];
                hid_pos.host(&mut hid_host);

                let p_rows = pts.dims().get()[0] as usize;
                let p_cols = pts.dims().get()[1] as usize;
                let mut pts_host = vec![0f32; p_rows * p_cols];
                pts.host(&mut pts_host);

                let eps = 1e-4f32;
                for i in 0..rows {
                    let hx = hid_host[i + 0*rows];
                    let hy = hid_host[i + 1*rows];
                    let hz = if cols > 2 { hid_host[i + 2*rows] } else { 0.0 };

                    let mut found: Option<usize> = None;
                    for r in 0..p_rows {
                        let px = pts_host[r + 0*p_rows];
                        let py = pts_host[r + 1*p_rows];
                        let pz = if p_cols > 2 { pts_host[r + 2*p_rows] } else { 0.0 };
                        if (hx - px).abs() <= eps && (hy - py).abs() <= eps && (hz - pz).abs() <= eps {
                            found = Some(r);
                            break;
                        }
                    }
                    match found {
                        Some(r) => println!("(USED) hidden[{i:>2}] <- CSV row {r}"),
                        None    => println!("(USED) hidden[{i:>2}] <- CSV row (not found)"),
                    }
                }
            } else {
                println!("(USED) hidden_size = 0");
            }
        }
        // === END DEBUG ===
        // ---- after: nn.neuron_pos = join(0, &tmp, &output_rows); ----

        // 1) reindex to match the 2+5+1 layout
        {
            let total_rows = arch_search.neural_network.neuron_pos.dims().get()[0] as u64;
            let idx_host: Vec<i32> = (0..(total_rows as i32)).collect();
            arch_search.neural_network.neuron_idx =
                arrayfire::Array::new(&idx_host, arrayfire::Dim4::new(&[total_rows, 1, 1, 1]));
            println!("(reindex) neuron_idx reset to [0..{}]", total_rows as i64 - 1);
        }

        // 2) force OUTPUT coords = CSV 最后一行（不再依赖 neuron_idx 的旧映射）
        {
            let nn = &mut arch_search.neural_network;

            let out_sz      = nn.netdata.output_size as usize;          // = 1
            let rows_total  = nn.neuron_pos.dims().get()[0] as usize;   // = 8 (2+5+1)
            let cols_total  = nn.neuron_pos.dims().get()[1] as usize;

            // CSV last row
            let n_pts  = pts.dims().get()[0] as i64;
            let p_cols = pts.dims().get()[1] as usize;
            let last   = arrayfire::rows(&pts, n_pts - 1, n_pts - 1);   // [1,3,1,1]
            let mut last_host = vec![0f32; p_cols];
            last.host(&mut last_host);

            // host copy, overwrite the **last out_sz rows**
            let mut pos_host = vec![0f32; rows_total * cols_total];
            nn.neuron_pos.host(&mut pos_host);

            for j in 0..out_sz {
                let row = rows_total - out_sz + j; // the last row(s) are outputs in 2+5+1 layout
                pos_host[row + 0*rows_total] = last_host[0];
                if cols_total > 1 && p_cols > 1 { pos_host[row + 1*rows_total] = last_host[1]; }
                if cols_total > 2 && p_cols > 2 { pos_host[row + 2*rows_total] = last_host[2]; }
            }

            nn.neuron_pos = arrayfire::Array::new(
                &pos_host,
                arrayfire::Dim4::new(&[rows_total as u64, cols_total as u64, 1, 1])
            );

            // sanity print: now the used output must be the CSV last row
            let pos_ordered = arrayfire::lookup(&nn.neuron_pos, &nn.neuron_idx, 0);
            let out_pos = arrayfire::rows(&pos_ordered,
                (rows_total as i64) - (out_sz as i64),
                (rows_total as i64) - 1
            );
            println!("(force-out B) output set to CSV last row [{:.4}, {:.4}, {:.4}]",
                last_host.get(0).copied().unwrap_or(0.0),
                last_host.get(1).copied().unwrap_or(0.0),
                last_host.get(2).copied().unwrap_or(0.0)
            );
            arrayfire::print(&out_pos);
        }


        //

        arch_search.neural_network.netdata.active_size =
            arch_search.neural_network.neuron_pos.dims()[0];

        raybnn::physics::initial_f32::assign_neuron_idx_with_buffer(
            max_input_size,
            max_output_size,
            &arch_search.neural_network.netdata,
            &arch_search.neural_network.neuron_pos,
            &mut arch_search.neural_network.neuron_idx,
        );

        // Expand hidden if needed
        if prev_target_neuron_size != neuron_size_vec[ii] {
            let cur_hidden =
                arch_search.neural_network.neuron_idx.dims()[0] - input_size - output_size;
            let target_hidden = neuron_size_vec[ii];
            prev_target_neuron_size = target_hidden;

            if target_hidden > cur_hidden {
                let add_cnt = target_hidden - cur_hidden;

                let add_neuron_options: add_neuron_option_type = add_neuron_option_type {
                    new_active_size: add_cnt,
                    init_connection_num: conn_vec[ii as usize].clone(),
                    input_neuron_con_rad: 8.0 * arch_search.neural_network.netdata.neuron_rad,
                    hidden_neuron_con_rad: 12.0 * arch_search.neural_network.netdata.neuron_rad,
                    output_neuron_con_rad: 8.0 * arch_search.neural_network.netdata.neuron_rad,
                };

                raybnn::physics::update_f32::add_neuron_to_existing3(
                    &add_neuron_options,
                    &mut arch_search,
                );
            } else {
                println!(
                    "[skip add] cur_hidden={} >= target_hidden={}, not adding neurons",
                    cur_hidden, target_hidden
                );
            }
        }

        raybnn::physics::initial_f32::assign_neuron_idx_with_buffer(
            max_input_size,
            max_output_size,
            &arch_search.neural_network.netdata,
            &arch_search.neural_network.neuron_pos,
            &mut arch_search.neural_network.neuron_idx,
        );

        let mut active_size = arch_search.neural_network.neuron_idx.dims()[0];
        arch_search.neural_network.netdata.active_size = active_size;


        
        WRowIdxCOO =
            raybnn::graph::large_sparse_i32::CSR_to_COO(&arch_search.neural_network.WRowIdxCSR);

        arch_search.neural_network.WRowIdxCSR = raybnn::graph::large_sparse_i32::COO_to_CSR(
            &WRowIdxCOO,
            arch_search.neural_network.netdata.neuron_size,
        );

        arrayfire::device_gc();
        arrayfire::sync(DEVICE);

        //Modify training dataset for smaller input
        if input_size != max_input_size {
            let mut tempRSSI = TOTAL_RSSI_TRAINX.clone();
            for (key, value) in &TOTAL_RSSI_TRAINX {
                let mut tempvec = value.clone();
                let veclen = tempvec.len() as u64;
                let mut formatarr = arrayfire::Array::new(
                    &tempvec,
                    arrayfire::Dim4::new(&[max_input_size, veclen / max_input_size, 1, 1]),
                );
                formatarr = arrayfire::rows(&formatarr, 0, (input_size - 1) as i64);
                tempvec = vec![f32::default(); formatarr.elements()];
                formatarr.host(&mut tempvec);
                tempRSSI.insert(key.clone(), tempvec);
            }
            RSSI_TRAINX = tempRSSI;
        }
        arrayfire::sync(DEVICE);

        let traj_steps = traj_size + proc_num - 1;

        let Z_dims = arrayfire::Dim4::new(&[
            arch_search.neural_network.netdata.neuron_size,
            batch_size,
            traj_steps,
            1,
        ]);
        let mut Z = arrayfire::constant::<f32>(0.0, Z_dims);
        let mut Q = arrayfire::constant::<f32>(0.0, Z_dims);

        let mut alpha0: f32 = 0.0001;

        let mut active_size = arch_search.neural_network.neuron_idx.dims()[0];
        let idxsel = arrayfire::rows(
            &arch_search.neural_network.neuron_idx,
            (active_size - output_size) as i64,
            (active_size - 1) as i64,
        );

        let Qslices: u64 = Q.dims()[2];

        let mut WRowIdxCOO2 =
            raybnn::graph::large_sparse_i32::CSR_to_COO(&arch_search.neural_network.WRowIdxCSR);

        let total_param_size = arch_search.neural_network.network_params.dims()[0];

        let mt_dims = arrayfire::Dim4::new(&[total_param_size, 1, 1, 1]);
        let mut mt = arrayfire::constant::<f32>(0.0, mt_dims);
        let mut vt = arrayfire::constant::<f32>(0.0, mt_dims);
        let mut grad = arrayfire::constant::<f32>(0.0, mt_dims);

        let mut Wseqs = [arrayfire::Seq::default()];
        let mut Hseqs = [arrayfire::Seq::default()];
        let mut Aseqs = [arrayfire::Seq::default()];
        let mut Bseqs = [arrayfire::Seq::default()];
        let mut Cseqs = [arrayfire::Seq::default()];
        let mut Dseqs = [arrayfire::Seq::default()];
        let mut Eseqs = [arrayfire::Seq::default()];

        let X_dims = arrayfire::Dim4::new(&[input_size, batch_size, traj_steps, 1]);
        let mut X = arrayfire::constant::<f32>(0.0, X_dims);

        let mut idxsel_out: nohash_hasher::IntMap<i64, arrayfire::Array<i32>> =
            nohash_hasher::IntMap::default();
        let mut valsel_out: nohash_hasher::IntMap<i64, arrayfire::Array<i32>> =
            nohash_hasher::IntMap::default();

        let mut cvec_out: nohash_hasher::IntMap<i64, arrayfire::Array<i32>> =
            nohash_hasher::IntMap::default();
        let mut dXsel_out: nohash_hasher::IntMap<i64, arrayfire::Array<i32>> =
            nohash_hasher::IntMap::default();

        let mut nrows_out: nohash_hasher::IntMap<i64, u64> = nohash_hasher::IntMap::default();
        let mut sparseval_out: nohash_hasher::IntMap<i64, arrayfire::Array<i32>> =
            nohash_hasher::IntMap::default();
        let mut sparsecol_out: nohash_hasher::IntMap<i64, arrayfire::Array<i32>> =
            nohash_hasher::IntMap::default();
        let mut sparserow_out: nohash_hasher::IntMap<i64, arrayfire::Array<i32>> =
            nohash_hasher::IntMap::default();

        let mut Hidxsel_out: nohash_hasher::IntMap<i64, arrayfire::Array<i32>> =
            nohash_hasher::IntMap::default();
        let mut Aidxsel_out: nohash_hasher::IntMap<i64, arrayfire::Array<i32>> =
            nohash_hasher::IntMap::default();
        let mut Bidxsel_out: nohash_hasher::IntMap<i64, arrayfire::Array<i32>> =
            nohash_hasher::IntMap::default();
        let mut Cidxsel_out: nohash_hasher::IntMap<i64, arrayfire::Array<i32>> =
            nohash_hasher::IntMap::default();
        let mut Didxsel_out: nohash_hasher::IntMap<i64, arrayfire::Array<i32>> =
            nohash_hasher::IntMap::default();
        let mut Eidxsel_out: nohash_hasher::IntMap<i64, arrayfire::Array<i32>> =
            nohash_hasher::IntMap::default();
        let mut combidxsel_out: nohash_hasher::IntMap<i64, arrayfire::Array<i32>> =
            nohash_hasher::IntMap::default();

        let mut dAseqs_out: nohash_hasher::IntMap<i64, [arrayfire::Seq<i32>; 2]> =
            nohash_hasher::IntMap::default();
        let mut dBseqs_out: nohash_hasher::IntMap<i64, [arrayfire::Seq<i32>; 2]> =
            nohash_hasher::IntMap::default();
        let mut dCseqs_out: nohash_hasher::IntMap<i64, [arrayfire::Seq<i32>; 2]> =
            nohash_hasher::IntMap::default();
        let mut dDseqs_out: nohash_hasher::IntMap<i64, [arrayfire::Seq<i32>; 2]> =
            nohash_hasher::IntMap::default();
        let mut dEseqs_out: nohash_hasher::IntMap<i64, [arrayfire::Seq<i32>; 2]> =
            nohash_hasher::IntMap::default();

        let WValuesdims0 = arch_search.neural_network.WColIdx.dims()[0];
        let network_paramsdims0 = arch_search.neural_network.network_params.dims()[0];
        let Hdims0 = (network_paramsdims0 - WValuesdims0) / 6;

        // Create backward graph
        raybnn::graph::path_f32::find_path_backward_group2(
            &arch_search.neural_network.netdata,
            traj_steps,
            traj_size,
            &WRowIdxCOO2,
            &arch_search.neural_network.WColIdx,
            &arch_search.neural_network.neuron_idx,
            WValuesdims0,
            Hdims0,
            Hdims0,
            Hdims0,
            Hdims0,
            Hdims0,
            Hdims0,
            &mut idxsel_out,
            &mut valsel_out,
            &mut cvec_out,
            &mut dXsel_out,
            &mut nrows_out,
            &mut sparseval_out,
            &mut sparserow_out,
            &mut sparsecol_out,
            &mut Hidxsel_out,
            &mut Aidxsel_out,
            &mut Bidxsel_out,
            &mut Cidxsel_out,
            &mut Didxsel_out,
            &mut Eidxsel_out,
            &mut combidxsel_out,
            &mut dAseqs_out,
            &mut dBseqs_out,
            &mut dCseqs_out,
            &mut dDseqs_out,
            &mut dEseqs_out,
            &mut Wseqs,
            &mut Hseqs,
            &mut Aseqs,
            &mut Bseqs,
            &mut Cseqs,
            &mut Dseqs,
            &mut Eseqs,
        );

        let train_X_dims = arrayfire::Dim4::new(&[input_size, batch_size, traj_size, 1]);
        let mut train_X = arrayfire::constant::<f32>(0.0, temp_dims);
        let Y_dims = arrayfire::Dim4::new(&[output_size, batch_size, traj_size, 1]);
        let mut Y = arrayfire::constant::<f32>(0.0, temp_dims);
        let mut batch_idx = 0;
        let epoch_num = (train_size / (batch_size * traj_size)) - 1;

        let eval_every: u64 = 20; // print every 20 epochs
        let mut best_train_acc: f32 = 0.0;

        let mut max_epoch = 1000;

        let mut loss_val = 100000.0;
        let mut loss_val2 = 100000.0;
        let mut prev_loss = 100000.0;

        arrayfire::device_gc();
        arrayfire::sync(DEVICE);

        // recorders
        let mut train_loss_hist: Vec<f32> = Vec::with_capacity(max_epoch as usize);
        let mut train_acc_hist: Vec<f32> = Vec::with_capacity(max_epoch as usize);

        //Training Loop
        for i in 0..max_epoch {
            batch_idx = i % epoch_num;

            train_X = arrayfire::Array::new(&RSSI_TRAINX[&batch_idx], train_X_dims);
            Y = arrayfire::Array::new(&RSSI_TRAINY[&batch_idx], Y_dims);
            arrayfire::set_slices(&mut X, &train_X, 0, (traj_size - 1) as i64);

            // Forward pass
            raybnn::neural::network_f32::state_space_forward_batch(
                &arch_search.neural_network.netdata,
                &X,
                &arch_search.neural_network.WRowIdxCSR,
                &arch_search.neural_network.WColIdx,
                &Wseqs,
                &Hseqs,
                &Aseqs,
                &Bseqs,
                &Cseqs,
                &Dseqs,
                &Eseqs,
                &arch_search.neural_network.network_params,
                &mut Z,
                &mut Q,
            );

            // Map 0/1 labels to -1/1 for loss/backward
            let Y_pm1 = arrayfire::mul(&Y, &arrayfire::constant::<f32>(2.0, Y.dims()), false)
                - arrayfire::constant::<f32>(1.0, Y.dims());

            // Get Yhat (outputs)
            let mut idxrs = arrayfire::Indexer::default();
            let seq1 = arrayfire::Seq::new(0.0f32, (batch_size - 1) as f32, 1.0);
            let seq2 = arrayfire::Seq::new((proc_num - 1) as f32, (Qslices - 1) as f32, 1.0);
            idxrs.set_index(&idxsel, 0, None);
            idxrs.set_index(&seq1, 1, None);
            idxrs.set_index(&seq2, 2, None);
            let Yhat = arrayfire::index_gen(&Q, idxrs);

            // Loss on -1/1 scale
            loss_val = raybnn::optimal::loss_f32::RMSE(&Yhat, &Y_pm1);
            if i == 0 {
                loss_val2 = loss_val;
            } else {
                loss_val2 = 0.99 * loss_val2 + 0.01 * loss_val;
            }

            // record metrics
            train_loss_hist.push(loss_val);

            // train accuracy (threshold 0, compare to original 0/1 labels)
            let acc_val: f32 = if output_size > 1 {
                let n_samples = (batch_size * traj_size) as u64;
                let newdims = arrayfire::Dim4::new(&[output_size, n_samples, 1, 1]);
                let yhat2 = arrayfire::moddims(&arrayfire::flat(&Yhat), newdims);
                let y2 = arrayfire::moddims(&arrayfire::flat(&Y), newdims);
                let (_vp, pred_idx) = arrayfire::imax(&yhat2, 0);
                let (_vt, true_idx) = arrayfire::imax(&y2, 0);
                let correct = arrayfire::eq(&pred_idx, &true_idx, false);
                let (sum_ok_u64, _sum_ok_imag) = arrayfire::count_all(&correct);
                (sum_ok_u64 as f32) / (n_samples as f32)
            } else {
                let yhat_pos = arrayfire::ge(
                    &Yhat,
                    &arrayfire::constant::<f32>(0.0, Yhat.dims()),
                    false,
                );
                // bool -> f32 (0/1)
                let ones = arrayfire::constant::<f32>(1.0, Yhat.dims());
                let zeros = arrayfire::constant::<f32>(0.0, Yhat.dims());
                let yhat_bin = arrayfire::select(&ones, &yhat_pos, &zeros);

                let correct_mask = arrayfire::eq(&yhat_bin, &Y, false);

                let (sum_ok_u64, _sum_ok_imag) = arrayfire::count_all(&correct_mask);
                (sum_ok_u64 as f32) / (Y.elements() as f32)
            };
            train_acc_hist.push(acc_val);

            if acc_val.is_finite() && acc_val > best_train_acc {
                best_train_acc = acc_val;
            }

            // print every N epochs
            if (i as u64) % eval_every == 0 {
                let (ymin, _) = arrayfire::min_all(&Yhat);
                let (ymax, _) = arrayfire::max_all(&Yhat);
                println!(
                    "[epoch {:4}] loss={:.6}  train_acc={:.4}  best_train_acc={:.4}  Yhat_range=[{:.3},{:.3}]",
                    i, loss_val, acc_val, best_train_acc, ymin, ymax
                );
            }

            // Backward pass (use -1/1 labels)
            raybnn::neural::network_f32::state_space_backward_group2(
                &arch_search.neural_network.netdata,
                &X,
                &arch_search.neural_network.network_params,
                &Z,
                &Q,
                &Y_pm1,
                raybnn::optimal::loss_f32::MSE_grad,
                &arch_search.neural_network.neuron_idx,
                &idxsel_out,
                &valsel_out,
                &cvec_out,
                &dXsel_out,
                &nrows_out,
                &sparseval_out,
                &sparserow_out,
                &sparsecol_out,
                &Hidxsel_out,
                &Aidxsel_out,
                &Bidxsel_out,
                &Cidxsel_out,
                &Didxsel_out,
                &Eidxsel_out,
                &combidxsel_out,
                &dAseqs_out,
                &dBseqs_out,
                &dCseqs_out,
                &dDseqs_out,
                &dEseqs_out,
                &mut grad,
            );

            //Update weights with ADAM
            raybnn::optimal::gd_f32::adam(0.9, 0.999, &mut grad, &mut mt, &mut vt);

            // a bit larger lr cap to escape zero outputs
            alpha0 = (0.003 / (loss_val + 1e-10)).min(0.02);

            // export training curves (loss, acc)
            {
                let n_hist = train_loss_hist.len() as u64;
                let loss_arr =
                    arrayfire::Array::new(&train_loss_hist, arrayfire::Dim4::new(&[n_hist, 1, 1, 1]));
                let acc_arr =
                    arrayfire::Array::new(&train_acc_hist, arrayfire::Dim4::new(&[n_hist, 1, 1, 1]));
                let metrics_arr = arrayfire::join(1, &loss_arr, &acc_arr); // [epoch, 2]
                let save_filename = format!("train_metrics_3b_input{}.csv", input_size);
                raybnn::export::dataloader_f32::write_arr_to_csv(&save_filename, &metrics_arr);
            }

            if ii == 11 {
                alpha0 = alpha0.min(0.005);
            }

            arch_search.neural_network.network_params =
                arch_search.neural_network.network_params + (alpha0 * -grad.clone());

            // if (i > 300) && ((i % 50) == 0) {
            //     if (prev_loss - loss_val).abs() / loss_val < 0.007 {
            //         break;
            //     }
            //     prev_loss = loss_val;
            // }
        }

        // ==== Evaluate TEST accuracy over all test batches (toggle) ====
        if DO_TEST_EVAL {
                        
            
            // [A] 4 type counter：00,01,10,11
            let mut tot = [0u64; 4];
            let mut cor = [0u64; 4];

            let mut correct_all: u64 = 0;
            let mut total_all: u64 = 0;

            // same dims as training
            let test_X_dims = arrayfire::Dim4::new(&[input_size, batch_size, traj_size, 1]);
            let test_Y_dims = arrayfire::Dim4::new(&[output_size, batch_size, traj_size, 1]);

            for (k, xvec) in &RSSI_TESTX {
                let test_X_batch = arrayfire::Array::new(xvec, test_X_dims);
                let test_Y_batch = arrayfire::Array::new(&RSSI_TESTY[k], test_Y_dims);

                arrayfire::set_slices(&mut X, &test_X_batch, 0, (traj_size - 1) as i64);

                raybnn::neural::network_f32::state_space_forward_batch(
                    &arch_search.neural_network.netdata,
                    &X,
                    &arch_search.neural_network.WRowIdxCSR,
                    &arch_search.neural_network.WColIdx,
                    &Wseqs,
                    &Hseqs,
                    &Aseqs,
                    &Bseqs,
                    &Cseqs,
                    &Dseqs,
                    &Eseqs,
                    &arch_search.neural_network.network_params,
                    &mut Z,
                    &mut Q,
                );

                // pick output slices
                let mut idxrs_t = arrayfire::Indexer::default();
                let seq1_t = arrayfire::Seq::new(0.0f32, (batch_size - 1) as f32, 1.0);
                let seq2_t =
                    arrayfire::Seq::new((proc_num - 1) as f32, (Qslices - 1) as f32, 1.0);
                idxrs_t.set_index(&idxsel, 0, None);
                idxrs_t.set_index(&seq1_t, 1, None);
                idxrs_t.set_index(&seq2_t, 2, None);
                let Yhat_test = arrayfire::index_gen(&Q, idxrs_t);

                // threshold 0 -> 0/1  (bool -> f32 use select)
                let yhat_pos = arrayfire::ge(
                    &Yhat_test,
                    &arrayfire::constant::<f32>(0.0, Yhat_test.dims()),
                    false,
                );
                let ones = arrayfire::constant::<f32>(1.0, Yhat_test.dims());
                let zeros = arrayfire::constant::<f32>(0.0, Yhat_test.dims());
                let yhat_bin = arrayfire::select(&ones, &yhat_pos, &zeros);

                let correct_mask = arrayfire::eq(&yhat_bin, &test_Y_batch, false);
                let (ok_u64, _imag) = arrayfire::count_all(&correct_mask);

                correct_all += ok_u64;
                total_all += test_Y_batch.elements() as u64;

                // [B] stats per category (00/01/10/11) samples number & correct number
                // 取两个输入通道（维度与 Yhat 对齐：1×batch×traj×1）
                let x0 = arrayfire::rows(&test_X_batch, 0, 0);
                let x1 = arrayfire::rows(&test_X_batch, 1, 1);

                // binarize to 0/1
                let half_x  = arrayfire::constant::<f32>(0.5, x0.dims());
                let ones_x  = arrayfire::constant::<f32>(1.0, x0.dims());
                let zeros_x = arrayfire::constant::<f32>(0.0, x0.dims());
                let x0b = arrayfire::select(&ones_x, &arrayfire::ge(&x0, &half_x, false), &zeros_x);
                let x1b = arrayfire::select(&ones_x, &arrayfire::ge(&x1, &half_x, false), &zeros_x);

                // four masks for 00,01,10,11
                let is00 = arrayfire::and(
                    &arrayfire::eq(&x0b, &zeros_x, false),
                    &arrayfire::eq(&x1b, &zeros_x, false),
                    false,
                );
                let is01 = arrayfire::and(
                    &arrayfire::eq(&x0b, &zeros_x, false),
                    &arrayfire::eq(&x1b, &ones_x,  false),
                    false,
                );
                let is10 = arrayfire::and(
                    &arrayfire::eq(&x0b, &ones_x,  false),
                    &arrayfire::eq(&x1b, &zeros_x, false),
                    false,
                );
                let is11 = arrayfire::and(
                    &arrayfire::eq(&x0b, &ones_x,  false),
                    &arrayfire::eq(&x1b, &ones_x,  false),
                    false,
                );

                // 各类样本总数
                let (t00, _) = arrayfire::count_all(&is00);
                let (t01, _) = arrayfire::count_all(&is01);
                let (t10, _) = arrayfire::count_all(&is10);
                let (t11, _) = arrayfire::count_all(&is11);

                // 各类“预测正确”的样本数（与 correct_mask 取 AND）
                let (c00, _) = arrayfire::count_all(&arrayfire::and(&is00, &correct_mask, false));
                let (c01, _) = arrayfire::count_all(&arrayfire::and(&is01, &correct_mask, false));
                let (c10, _) = arrayfire::count_all(&arrayfire::and(&is10, &correct_mask, false));
                let (c11, _) = arrayfire::count_all(&arrayfire::and(&is11, &correct_mask, false));

                // 累加到全局计数器
                tot[0] += t00; cor[0] += c00;
                tot[1] += t01; cor[1] += c01;
                tot[2] += t10; cor[2] += c10;
                tot[3] += t11; cor[3] += c11;

            }

            let test_acc = (correct_all as f32) / (total_all as f32);
            println!(
                "Binary accuracy on TEST set: {:.4} (over {} samples)",
                test_acc, total_all
            );

            // [C] print acc base on category
            let acc = |c: u64, t: u64| if t > 0 { (c as f32) / (t as f32) } else { 0.0 };
            println!("Per-pattern accuracy:");
            println!("  00: {}/{} = {:.3}", cor[0], tot[0], acc(cor[0], tot[0]));
            println!("  01: {}/{} = {:.3}", cor[1], tot[1], acc(cor[1], tot[1]));
            println!("  10: {}/{} = {:.3}", cor[2], tot[2], acc(cor[2], tot[2]));
            println!("  11: {}/{} = {:.3}", cor[3], tot[3], acc(cor[3], tot[3]));

        }

        arrayfire::sync(DEVICE);

        let WValuesdims0 = arch_search.neural_network.WColIdx.dims()[0];
        let network_paramsdims0 = arch_search.neural_network.network_params.dims()[0];
        let Hdims0 = (network_paramsdims0 - WValuesdims0) / 6;

        let Wstart = 0;
        let Wend = (WValuesdims0 as i64) - 1;
        let Hstart = Wend + 1;
        let Hend = Hstart + (Hdims0 as i64) - 1;
        let Astart = Hend + 1;
        let Aend = Astart + (Hdims0 as i64) - 1;
        let Bstart = Aend + 1;
        let Bend = Bstart + (Hdims0 as i64) - 1;
        let Cstart = Bend + 1;
        let Cend = Cstart + (Hdims0 as i64) - 1;
        let Dstart = Cend + 1;
        let Dend = Dstart + (Hdims0 as i64) - 1;
        let Estart = Dend + 1;
        let Eend = Estart + (Hdims0 as i64) - 1;

        let Wseqs2 = [arrayfire::Seq::new(Wstart as i32, Wend as i32, 1i32)];
        let Hseqs2 = [arrayfire::Seq::new(Hstart as i32, Hend as i32, 1i32)];
        let Aseqs2 = [arrayfire::Seq::new(Astart as i32, Aend as i32, 1i32)];
        let Bseqs2 = [arrayfire::Seq::new(Bstart as i32, Bend as i32, 1i32)];
        let Cseqs2 = [arrayfire::Seq::new(Cstart as i32, Cend as i32, 1i32)];
        let Dseqs2 = [arrayfire::Seq::new(Dstart as i32, Dend as i32, 1i32)];
        let Eseqs2 = [arrayfire::Seq::new(Estart as i32, Eend as i32, 1i32)];

        let mut WValues = arrayfire::index(&arch_search.neural_network.network_params, &Wseqs2);
        let H = arrayfire::index(&arch_search.neural_network.network_params, &Hseqs2);
        let A = arrayfire::index(&arch_search.neural_network.network_params, &Aseqs2);
        let B = arrayfire::index(&arch_search.neural_network.network_params, &Bseqs2);
        let C = arrayfire::index(&arch_search.neural_network.network_params, &Cseqs2);
        let D = arrayfire::index(&arch_search.neural_network.network_params, &Dseqs2);
        let E = arrayfire::index(&arch_search.neural_network.network_params, &Eseqs2);

        //Save dataset
        let filename = format!("before_delete_WRowIdxCOO.csv");
        raybnn::export::dataloader_i32::write_arr_to_csv(&filename, &WRowIdxCOO2);

        let filename = format!("before_delete_WColIdx.csv");
        raybnn::export::dataloader_i32::write_arr_to_csv(
            &filename,
            &arch_search.neural_network.WColIdx,
        );

        let save_filename = format!("before_delete_WValues.csv");
        raybnn::export::dataloader_f32::write_arr_to_csv(&save_filename, &WValues);

        println!("ii {}", ii);
        if ii == 10 {
            let del_num = (0.05f64 * (WValues.dims()[0] as f64)) as u64;
            raybnn::graph::adjacency_f32::delete_weights_with_prob(
                &mut WValues,
                &mut WRowIdxCOO2,
                &mut arch_search.neural_network.WColIdx,
                del_num,
            );

            let filename = format!("after_delete_WRowIdxCOO.csv");
            raybnn::export::dataloader_i32::write_arr_to_csv(&filename, &WRowIdxCOO2);

            let filename = format!("after_delete_WColIdx.csv");
            raybnn::export::dataloader_i32::write_arr_to_csv(
                &filename,
                &arch_search.neural_network.WColIdx,
            );

            let save_filename = format!("after_delete_WValues.csv");
            raybnn::export::dataloader_f32::write_arr_to_csv(&save_filename, &WValues);
        }
    }
}

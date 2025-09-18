/*
Plot Figure 3b (XOR) — with accuracy printing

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

use raybnn::physics::update_f32::add_neuron_option_type;

// ---- Accuracy helper --------------------------------------------------------
fn binary_accuracy(y_pred: &arrayfire::Array<f32>, y_true: &arrayfire::Array<f32>) -> f32 {
    // 若模型输出未过 Sigmoid，这里做一次 Sigmoid 再阈值更稳妥
    let y_prob = arrayfire::sigmoid(y_pred);

    // 预测二值化（第三个参数为 batch，对同形状数组用 false）
    let thr_pred = arrayfire::constant::<f32>(0.5, y_prob.dims());
    let pred_bin = arrayfire::gt(&y_prob, &thr_pred, false); // bool array

    // 标签二值化（容忍浮点 0/1）
    let thr_true = arrayfire::constant::<f32>(0.5, y_true.dims());
    let true_bin = arrayfire::gt(y_true, &thr_true, false); // bool array

    // 逐元素相等 => 是否预测正确
    let correct = arrayfire::eq(&pred_bin, &true_bin, false); // bool
    let correct_f: arrayfire::Array<f32> = correct.cast::<f32>(); // 1.0/0.0

    // sum / 总元素数
    let (sum_correct, _imag) = arrayfire::sum_all(&correct_f);
    let total = correct.elements() as f32;
    sum_correct / total
}

// 已有：fn binary_accuracy(...)

// 新增：对第三维(时间/round)逐个切片，返回长度=traj_size 的准确率数组
fn per_round_accuracy(y_pred_4d: &arrayfire::Array<f32>, y_true_4d: &arrayfire::Array<f32>) -> Vec<f32> {
    let rounds = y_true_4d.dims()[2]; // traj_size
    let mut accs: Vec<f32> = Vec::with_capacity(rounds as usize);

    for t in 0..rounds {
        // 仅切第3维(从0开始：0=out,1=batch,2=round,3=dummy)
        let mut idx = arrayfire::Indexer::default();
        let seq_t = arrayfire::Seq::new(t as f32, t as f32, 1.0);
        idx.set_index(&seq_t, 2, None);

        let ypt = arrayfire::index_gen(y_pred_4d, idx.clone());
        let ytt = arrayfire::index_gen(y_true_4d, idx);

        let acc_t = binary_accuracy(&ypt, &ytt);
        accs.push(acc_t);
    }
    accs
}

// -----------------------------------------------------------------------------

#[allow(unused_must_use)]
fn main() {
    //Set CUDA and GPU Device 0
    arrayfire::set_backend(BACK_END);
    arrayfire::set_device(DEVICE);
    arrayfire::set_seed(1232);

    arrayfire::sync(DEVICE);
    arrayfire::device_gc();
    arrayfire::sync(DEVICE);

    // 固定输入为 2，输出为 1（XOR）
    let conn_vec: Vec<u64> =        vec![10, 10, 10, 50, 60, 20, 20, 20, 20, 20, 10];
    let neuron_size_vec: Vec<u64> = vec![40, 50, 70, 160, 170, 180, 190, 200, 230, 270, 300];
    let arg_input_vec: Vec<u64> =   vec![2,   2,  2,  2,   2,   2,   2,   2,   2,   2,   2];

    let dir_path = "/tmp/".to_string();

    // Net params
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

    //Create Start Neural Network
    println!("Creating Network");

    let mut arch_search = raybnn::interface::automatic_f32::create_start_archtecture(
        input_size, max_input_size,
        output_size, max_output_size,
        max_neuron_size,
        batch_size, traj_size,
        &dir_path
    );

    arch_search.neural_network.netdata.proc_num = proc_num;

    //Load dataset (XOR)
    println!("Load Dataset");

    // 如果你有独立的 XOR_TESTX.dat，请改这里；没有的话先用 TRAINX 代替
    let TOTAL_RSSI_TESTX = raybnn::export::dataloader_f32::file_to_hash_cpu(
        "./test_data/XOR_TESTX.dat", // 或者 "./test_data/XOR_TESTX.dat"
        max_input_size,
        batch_size * traj_size
    );
    let RSSI_TESTY = raybnn::export::dataloader_f32::file_to_hash_cpu(
        "./test_data/XOR_TESTY_cls.dat", // 0/1 标签
        output_size,
        batch_size * traj_size
    );
    arrayfire::sync(DEVICE);

    let mut RSSI_TESTX = TOTAL_RSSI_TESTX.clone();

    let TOTAL_RSSI_TRAINX = raybnn::export::dataloader_f32::file_to_hash_cpu(
        "./test_data/XOR_TRAINX.dat",
        max_input_size,
        batch_size * traj_size
    );
    let RSSI_TRAINY = raybnn::export::dataloader_f32::file_to_hash_cpu(
        "./test_data/XOR_TRAINY_cls.dat", // 0/1 标签
        output_size,
        batch_size * traj_size
    );
    arrayfire::sync(DEVICE);

    let mut RSSI_TRAINX = TOTAL_RSSI_TRAINX.clone();

    //Transfer Learning Training Loop
    let mut prev_target_neuron_size = 0;

    for ii in 0..arg_input_vec.len() {
        RSSI_TRAINX = TOTAL_RSSI_TRAINX.clone();
        RSSI_TESTX = TOTAL_RSSI_TESTX.clone();

        arch_search.neural_network.neuron_pos = arrayfire::rows(
            &arch_search.neural_network.neuron_pos,
            input_size as i64,
            (arch_search.neural_network.neuron_pos.dims()[0] - 1) as i64
        );

        input_size = arg_input_vec[ii].clone();
        arch_search.neural_network.netdata.input_size = input_size;

        let mut WRowIdxCOO = raybnn::graph::large_sparse_i32::CSR_to_COO(&arch_search.neural_network.WRowIdxCSR);

        arch_search.neural_network.netdata.neuron_std = 0.001;
        arch_search.neural_network.netdata.con_rad =
            (arch_search.neural_network.netdata.sphere_rad / (proc_num as f32)) * 2.0;

        //Initialize Input Neurons
        let input_neurons = raybnn::physics::initial_f32::create_spaced_input_neuron_on_sphere_1D(
            arch_search.neural_network.netdata.sphere_rad + 0.2,
            input_size
        );

        arch_search.neural_network.neuron_pos =
            arrayfire::join(0, &input_neurons, &arch_search.neural_network.neuron_pos);

        arch_search.neural_network.netdata.active_size =
            arch_search.neural_network.neuron_pos.dims()[0];

        raybnn::physics::initial_f32::assign_neuron_idx_with_buffer(
            max_input_size,
            max_output_size,
            &arch_search.neural_network.netdata,
            &arch_search.neural_network.neuron_pos,
            &mut arch_search.neural_network.neuron_idx,
        );

        // Modify Input Dimensions
        if prev_target_neuron_size != neuron_size_vec[ii] {
            let new_neuron_num = neuron_size_vec[ii]
                - (arch_search.neural_network.neuron_idx.dims()[0] - input_size - output_size);

            prev_target_neuron_size = neuron_size_vec[ii];

            let add_neuron_options: add_neuron_option_type = add_neuron_option_type {
                new_active_size: new_neuron_num,
                init_connection_num: conn_vec[ii as usize].clone(),
                input_neuron_con_rad: 60.0 * arch_search.neural_network.netdata.neuron_rad,
                hidden_neuron_con_rad: 110.0 * arch_search.neural_network.netdata.neuron_rad,
                output_neuron_con_rad: 60.0 * arch_search.neural_network.netdata.neuron_rad,
            };

            raybnn::physics::update_f32::add_neuron_to_existing3(
                &add_neuron_options,
                &mut arch_search,
            );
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

        WRowIdxCOO = raybnn::graph::large_sparse_i32::CSR_to_COO(&arch_search.neural_network.WRowIdxCSR);
        arch_search.neural_network.WRowIdxCSR =
            raybnn::graph::large_sparse_i32::COO_to_CSR(&WRowIdxCOO, arch_search.neural_network.netdata.neuron_size);

        arrayfire::device_gc();
        arrayfire::sync(DEVICE);

        // Modify training dataset (这里 input_size 已固定为 2，逻辑保留无妨)
        if input_size != max_input_size {
            let mut tempRSSI = TOTAL_RSSI_TRAINX.clone();

            for (key, value) in &TOTAL_RSSI_TRAINX {
                let mut tempvec = value.clone();
                let veclen = tempvec.len() as u64;
                let mut formatarr = arrayfire::Array::new(
                    &tempvec,
                    arrayfire::Dim4::new(&[max_input_size, veclen / max_input_size, 1, 1])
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

        let Z_dims = arrayfire::Dim4::new(&[arch_search.neural_network.netdata.neuron_size, batch_size, traj_steps, 1]);
        let mut Z = arrayfire::constant::<f32>(0.0, Z_dims);
        let mut Q = arrayfire::constant::<f32>(0.0, Z_dims);

        let mut alpha0: f32 = 0.0001;

        let mut active_size = arch_search.neural_network.neuron_idx.dims()[0];
        let idxsel = arrayfire::rows(
            &arch_search.neural_network.neuron_idx,
            (active_size - output_size) as i64,
            (active_size - 1) as i64
        );
        let Qslices: u64 = Q.dims()[2];

        let mut WRowIdxCOO = raybnn::graph::large_sparse_i32::CSR_to_COO(&arch_search.neural_network.WRowIdxCSR);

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

        let mut idxsel_out: nohash_hasher::IntMap<i64, arrayfire::Array<i32>> = nohash_hasher::IntMap::default();
        let mut valsel_out: nohash_hasher::IntMap<i64, arrayfire::Array<i32>> = nohash_hasher::IntMap::default();

        let mut cvec_out: nohash_hasher::IntMap<i64, arrayfire::Array<i32>> = nohash_hasher::IntMap::default();
        let mut dXsel_out: nohash_hasher::IntMap<i64, arrayfire::Array<i32>> = nohash_hasher::IntMap::default();

        let mut nrows_out: nohash_hasher::IntMap<i64, u64> = nohash_hasher::IntMap::default();
        let mut sparseval_out: nohash_hasher::IntMap<i64, arrayfire::Array<i32>> = nohash_hasher::IntMap::default();
        let mut sparsecol_out: nohash_hasher::IntMap<i64, arrayfire::Array<i32>> = nohash_hasher::IntMap::default();
        let mut sparserow_out: nohash_hasher::IntMap<i64, arrayfire::Array<i32>> = nohash_hasher::IntMap::default();

        let mut Hidxsel_out: nohash_hasher::IntMap<i64, arrayfire::Array<i32>> = nohash_hasher::IntMap::default();
        let mut Aidxsel_out: nohash_hasher::IntMap<i64, arrayfire::Array<i32>> = nohash_hasher::IntMap::default();
        let mut Bidxsel_out: nohash_hasher::IntMap<i64, arrayfire::Array<i32>> = nohash_hasher::IntMap::default();
        let mut Cidxsel_out: nohash_hasher::IntMap<i64, arrayfire::Array<i32>> = nohash_hasher::IntMap::default();
        let mut Didxsel_out: nohash_hasher::IntMap<i64, arrayfire::Array<i32>> = nohash_hasher::IntMap::default();
        let mut Eidxsel_out: nohash_hasher::IntMap<i64, arrayfire::Array<i32>> = nohash_hasher::IntMap::default();
        let mut combidxsel_out: nohash_hasher::IntMap<i64, arrayfire::Array<i32>> = nohash_hasher::IntMap::default();

        let mut dAseqs_out: nohash_hasher::IntMap<i64, [arrayfire::Seq<i32>; 2]> = nohash_hasher::IntMap::default();
        let mut dBseqs_out: nohash_hasher::IntMap<i64, [arrayfire::Seq<i32>; 2]> = nohash_hasher::IntMap::default();
        let mut dCseqs_out: nohash_hasher::IntMap<i64, [arrayfire::Seq<i32>; 2]> = nohash_hasher::IntMap::default();
        let mut dDseqs_out: nohash_hasher::IntMap<i64, [arrayfire::Seq<i32>; 2]> = nohash_hasher::IntMap::default();
        let mut dEseqs_out: nohash_hasher::IntMap<i64, [arrayfire::Seq<i32>; 2]> = nohash_hasher::IntMap::default();

        let WValuesdims0 = arch_search.neural_network.WColIdx.dims()[0];
        let network_paramsdims0 = arch_search.neural_network.network_params.dims()[0];
        let Hdims0 = (network_paramsdims0 - WValuesdims0) / 6;

        //Create backward graph
        raybnn::graph::path_f32::find_path_backward_group2(
            &arch_search.neural_network.netdata,
            traj_steps,
            traj_size,
            &WRowIdxCOO,
            &arch_search.neural_network.WColIdx,
            &arch_search.neural_network.neuron_idx,
            WValuesdims0, Hdims0, Hdims0, Hdims0, Hdims0, Hdims0, Hdims0,
            &mut idxsel_out, &mut valsel_out,
            &mut cvec_out, &mut dXsel_out,
            &mut nrows_out, &mut sparseval_out, &mut sparserow_out, &mut sparsecol_out,
            &mut Hidxsel_out, &mut Aidxsel_out, &mut Bidxsel_out, &mut Cidxsel_out, &mut Didxsel_out, &mut Eidxsel_out, &mut combidxsel_out,
            &mut dAseqs_out, &mut dBseqs_out, &mut dCseqs_out, &mut dDseqs_out, &mut dEseqs_out,
            &mut Wseqs, &mut Hseqs, &mut Aseqs, &mut Bseqs, &mut Cseqs, &mut Dseqs, &mut Eseqs
        );

        let train_X_dims = arrayfire::Dim4::new(&[input_size, batch_size, traj_size, 1]);
        let mut train_X = arrayfire::constant::<f32>(0.0, temp_dims);
        let Y_dims = arrayfire::Dim4::new(&[output_size, batch_size, traj_size, 1]);
        let mut Y = arrayfire::constant::<f32>(0.0, temp_dims);
        let mut batch_idx = 0;
        let epoch_num = (train_size / (batch_size * traj_size)) - 1;

        let mut max_epoch = 1000;

        let mut loss_val = 100000.0;
        let mut loss_val2 = 100000.0;
        let mut prev_loss = 100000.0;

        arrayfire::device_gc();
        arrayfire::sync(DEVICE);

        //Training Loop
        for i in 0..max_epoch {
            batch_idx = i % epoch_num;

            train_X = arrayfire::Array::new(&RSSI_TRAINX[&batch_idx], train_X_dims);
            Y = arrayfire::Array::new(&RSSI_TRAINY[&batch_idx], Y_dims);
            arrayfire::set_slices(&mut X, &train_X, 0, (traj_size - 1) as i64);

            //Forward pass
            raybnn::neural::network_f32::state_space_forward_batch(
                &arch_search.neural_network.netdata,
                &X,
                &arch_search.neural_network.WRowIdxCSR,
                &arch_search.neural_network.WColIdx,
                &Wseqs, &Hseqs, &Aseqs, &Bseqs, &Cseqs, &Dseqs, &Eseqs,
                &arch_search.neural_network.network_params,
                &mut Z, &mut Q
            );

            //Get Yhat
            let mut idxrs = arrayfire::Indexer::default();
            let seq1 = arrayfire::Seq::new(0.0f32, (batch_size - 1) as f32, 1.0);
            let seq2 = arrayfire::Seq::new((proc_num - 1) as f32, (Qslices - 1) as f32, 1.0);
            idxrs.set_index(&idxsel, 0, None);
            idxrs.set_index(&seq1, 1, None);
            idxrs.set_index(&seq2, 2, None);
            let Yhat = arrayfire::index_gen(&Q, idxrs);
            loss_val = raybnn::optimal::loss_f32::RMSE(&Yhat, &Y);

            if i == 0 {
                loss_val2 = loss_val;
            } else {
                loss_val2 = 0.99 * loss_val2 + 0.01 * loss_val;
            }

            //Backward pass
            raybnn::neural::network_f32::state_space_backward_group2(
                &arch_search.neural_network.netdata,
                &X,
                &arch_search.neural_network.network_params,
                &Z,
                &Q,
                &Y,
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
            raybnn::optimal::gd_f32::adam(
                0.9,
                0.999,
                &mut grad,
                &mut mt,
                &mut vt
            );

            let eps = 1e-10f32;
            alpha0 = (0.002 / (loss_val + eps)).min(0.007);
            if ii == 11 {
                alpha0 = alpha0.min(0.005);
            }
            arch_search.neural_network.network_params =
                arch_search.neural_network.network_params + (alpha0 * -grad.clone());

            if (i > 300) && ((i % 50) == 0) {
                if (prev_loss - loss_val).abs() / loss_val < 0.007 {
                    break;
                }
                prev_loss = loss_val;
            }
        }

        // ===== Evaluate on TEST set: compute Accuracy =====
        let test_epoch_num = (test_size / (batch_size * traj_size)) - 1;
        let mut acc_sum: f32 = 0.0;
        let mut acc_cnt: u64 = 0;

        for j in 0..test_epoch_num {
            // 取一个测试 batch
            let test_X = arrayfire::Array::new(
                &RSSI_TESTX[&j],
                arrayfire::Dim4::new(&[input_size, batch_size, traj_size, 1])
            );
            let Y_test = arrayfire::Array::new(
                &RSSI_TESTY[&j],
                arrayfire::Dim4::new(&[output_size, batch_size, traj_size, 1])
            );

            // 写入到 X 的各 slice
            arrayfire::set_slices(&mut X, &test_X, 0, (traj_size - 1) as i64);

            // 前向
            raybnn::neural::network_f32::state_space_forward_batch(
                &arch_search.neural_network.netdata,
                &X,
                &arch_search.neural_network.WRowIdxCSR,
                &arch_search.neural_network.WColIdx,
                &Wseqs, &Hseqs, &Aseqs, &Bseqs, &Cseqs, &Dseqs, &Eseqs,
                &arch_search.neural_network.network_params,
                &mut Z, &mut Q
            );

            // 取输出 Yhat（保持训练时一致的切片方式）
            let mut idxrs_t = arrayfire::Indexer::default();
            let seq1_t = arrayfire::Seq::new(0.0f32, (batch_size - 1) as f32, 1.0);
            let seq2_t = arrayfire::Seq::new((proc_num - 1) as f32, (Q.dims()[2] - 1) as f32, 1.0);
            idxrs_t.set_index(&idxsel, 0, None);
            idxrs_t.set_index(&seq1_t, 1, None);
            idxrs_t.set_index(&seq2_t, 2, None);
            let Yhat_test = arrayfire::index_gen(&Q, idxrs_t);

            // 计算这个 batch 的 accuracy
            let acc_batch = binary_accuracy(&Yhat_test, &Y_test);
            acc_sum += acc_batch;
            acc_cnt += 1;

            // （可选）保存预测与标签
            // let pred_path = format!("test_pred_batch{:04}.csv", j);
            // let act_path  = format!("test_act_batch{:04}.csv", j);
            // raybnn::export::dataloader_f32::write_arr_to_csv(&pred_path, &Yhat_test);
            // raybnn::export::dataloader_f32::write_arr_to_csv(&act_path,  &Y_test);
        }

        let test_acc = acc_sum / (acc_cnt as f32);
        println!("========== Test accuracy: {:.2}% ==========", test_acc * 100.0);

        arrayfire::sync(DEVICE);

        // （下面原有的保存/删边逻辑保持不变）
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

        let Wseqs = [arrayfire::Seq::new(Wstart as i32, Wend as i32, 1i32)];
        let Hseqs = [arrayfire::Seq::new(Hstart as i32, Hend as i32, 1i32)];
        let Aseqs = [arrayfire::Seq::new(Astart as i32, Aend as i32, 1i32)];
        let Bseqs = [arrayfire::Seq::new(Bstart as i32, Bend as i32, 1i32)];
        let Cseqs = [arrayfire::Seq::new(Cstart as i32, Cend as i32, 1i32)];
        let Dseqs = [arrayfire::Seq::new(Dstart as i32, Dend as i32, 1i32)];
        let Eseqs = [arrayfire::Seq::new(Estart as i32, Eend as i32, 1i32)];

        let mut WValues = arrayfire::index(&arch_search.neural_network.network_params, &Wseqs);
        let H = arrayfire::index(&arch_search.neural_network.network_params, &Hseqs);
        let A = arrayfire::index(&arch_search.neural_network.network_params, &Aseqs);
        let B = arrayfire::index(&arch_search.neural_network.network_params, &Bseqs);
        let C = arrayfire::index(&arch_search.neural_network.network_params, &Cseqs);
        let D = arrayfire::index(&arch_search.neural_network.network_params, &Dseqs);
        let E = arrayfire::index(&arch_search.neural_network.network_params, &Eseqs);

        let filename = format!("before_delete_WRowIdxCOO.csv");
        raybnn::export::dataloader_i32::write_arr_to_csv(&filename, &WRowIdxCOO);

        let filename = format!("before_delete_WColIdx.csv");
        raybnn::export::dataloader_i32::write_arr_to_csv(&filename, &arch_search.neural_network.WColIdx);

        let save_filename = format!("before_delete_WValues.csv");
        raybnn::export::dataloader_f32::write_arr_to_csv(&save_filename, &WValues);

        println!("ii {}", ii);
        if ii == 10 {
            let del_num = (0.05f64 * (WValues.dims()[0] as f64)) as u64;
            raybnn::graph::adjacency_f32::delete_weights_with_prob(
                &mut WValues,
                &mut WRowIdxCOO,
                &mut arch_search.neural_network.WColIdx,
                del_num
            );

            let filename = format!("after_delete_WRowIdxCOO.csv");
            raybnn::export::dataloader_i32::write_arr_to_csv(&filename, &WRowIdxCOO);

            let filename = format!("after_delete_WColIdx.csv");
            raybnn::export::dataloader_i32::write_arr_to_csv(&filename, &arch_search.neural_network.WColIdx);

            let save_filename = format!("after_delete_WValues.csv");
            raybnn::export::dataloader_f32::write_arr_to_csv(&save_filename, &WValues);
        }
    }
}

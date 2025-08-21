use arrayfire as af;
use crate::neural::network_f32::network_metadata_type as NetworkMetadata;
use arrayfire::Dim4;
use arrayfire::{Array, Seq, index, index_gen, assign_gen, lookup, matmul, sum, tile, constant, join};
use crate::graph::large_sparse_i32::COO_batch_find;

use crate::graph::large_sparse_u64::COO_batch_find as COO_batch_find_u64;
use crate::graph::large_sparse_i32::remap_rows;
use crate::graph::tree_i32::find_unique;

use crate::graph::adjacency_f32::get_global_weight_idx;
use crate::graph::adjacency_f32::get_global_weight_idx2;
use crate::neural::network_f32::network_metadata_type;
const COO_find_limit: u64 = 1500000000;


pub fn find_path_backward_snn(
    netdata: &network_metadata_type,
    Xslices: u64,               
    Yslices: u64,               
    WRowIdxCOO: &arrayfire::Array<i32>,  
    WColIdx: &arrayfire::Array<i32>,     
    neuron_idx: &arrayfire::Array<i32>,  

    Wdims0: u64,
    Hdims0: u64,
    Hidxsel_out: &mut nohash_hasher::IntMap<i64, arrayfire::Array<i32> >,

    // Output maps (only W-related)
    idxsel_out: &mut nohash_hasher::IntMap<i64, arrayfire::Array<i32>>,
    valsel_out: &mut nohash_hasher::IntMap<i64, arrayfire::Array<i32>>,
    cvec_out:   &mut nohash_hasher::IntMap<i64, arrayfire::Array<i32>>,
    dXsel_out:  &mut nohash_hasher::IntMap<i64, arrayfire::Array<i32>>,
    nrows_out:  &mut nohash_hasher::IntMap<i64, u64>,
    sparseval_out: &mut nohash_hasher::IntMap<i64, arrayfire::Array<i32>>,
    sparserow_out: &mut nohash_hasher::IntMap<i64, arrayfire::Array<i32>>,
    sparsecol_out: &mut nohash_hasher::IntMap<i64, arrayfire::Array<i32>>,
    // Sequence for W (index range of W in a global parameter vector, if needed)
    Wseqs: &mut [arrayfire::Seq<i32>; 1],
    Hseqs: &mut [arrayfire::Seq<i32>; 1]


) {
     let neuron_size: u64 = netdata.neuron_size.clone();
	let input_size: u64 = netdata.input_size.clone();
	let output_size: u64 = netdata.output_size.clone();
	let proc_num: u64 = netdata.proc_num.clone();
	let active_size: u64 = netdata.active_size.clone();
	let space_dims: u64 = netdata.space_dims.clone();
	let step_num: u64 = netdata.step_num.clone();
    let batch_size: u64 = netdata.batch_size.clone();

    let COO_batch_size = 1 + ((COO_find_limit / WRowIdxCOO.dims()[0]) as u64);
     let total_neurons = neuron_idx.dims()[0];  
    let start_idx = (total_neurons - output_size) as i64;
    let end_idx   = (total_neurons - 1) as i64;
     let mut idxsel = arrayfire::rows(neuron_idx, start_idx, end_idx);
    let output_idxsel: Array<i32> = idxsel.clone();  // keep a copy of output neuron indices
    let scalar_dim = arrayfire::Dim4::new(&[1,1,1,1]);
    let mut valsel    = arrayfire::constant::<i32>(0, scalar_dim);
    let mut rvec: Array<i32>      = arrayfire::constant::<i32>(0, scalar_dim);
    let mut cvec      = arrayfire::constant::<i32>(0, scalar_dim);
    let mut dXsel     = arrayfire::constant::<i32>(0, scalar_dim);
    let mut sparseval = arrayfire::constant::<i32>(0, scalar_dim);
    let mut sparsecol = arrayfire::constant::<i32>(0, scalar_dim);
    let mut sparserow = arrayfire::constant::<i32>(0, scalar_dim);
        let mut yslicidx = (Yslices - 1) as i64;
    let mut new_idxsel = arrayfire::rows(neuron_idx, (active_size-output_size) as i64, (active_size-1)   as i64);
        let Hoffset = Wdims0 as i32;
    let mut Hidxsel = idxsel.clone();

        for t in (0i64..(Xslices as i64)).rev() {
            

        idxsel = new_idxsel.clone();
        
        idxsel_out.insert(t, idxsel.clone());
         Hidxsel = Hoffset + idxsel.clone();
         Hidxsel_out.insert(t, Hidxsel.clone());

        valsel = COO_batch_find(WRowIdxCOO, &idxsel, COO_batch_size);
        valsel_out.insert(t, valsel.clone());

        rvec = arrayfire::lookup(WRowIdxCOO, &valsel, 0);  // target neuron indices (should all be in idxsel)
        cvec = arrayfire::lookup(WColIdx,    &valsel, 0);  // source neuron indices
        cvec_out.insert(t, cvec.clone());


        dXsel = remap_rows(&rvec, &idxsel, neuron_size);
        dXsel_out.insert(t, dXsel.clone());

        let global_idx = get_global_weight_idx2(neuron_size, &rvec, &cvec);
        let (_, idx_order) = arrayfire::sort_index(&global_idx, 0, true);

        sparseval = arrayfire::lookup(&valsel, &idx_order, 0);  //
        sparsecol = arrayfire::lookup(&rvec,   &idx_order, 0);  //


        let mut idx_map = arrayfire::constant::<i32>(0, arrayfire::Dim4::new(&[neuron_size, 1, 1, 1]));
        let count_indices = arrayfire::iota::<i32>(idxsel.dims(), arrayfire::Dim4::new(&[1,1,1,1]));
        let idxsel_view = idxsel.clone();              
        let mut indexer = arrayfire::Indexer::default();
        indexer.set_index(&idxsel_view, 0, None);
        arrayfire::assign_gen(&mut idx_map, &indexer, &count_indices);
        sparsecol = arrayfire::lookup(&idx_map, &sparsecol, 0);
    
        sparserow = arrayfire::lookup(&cvec, &idx_order, 0); 
        let ones = arrayfire::constant::<i32>(1, sparserow.dims());
        let (_, counts_per_source) = arrayfire::sum_by_key(&sparserow, &ones, 0);
        let num_sources = counts_per_source.dims()[0]; 
        nrows_out.insert(t, num_sources as u64);
        let mut row_ptr = arrayfire::accum(&counts_per_source, 0);
        let zero = arrayfire::constant::<i32>(0, arrayfire::Dim4::new(&[1,1,1,1]));
        row_ptr = arrayfire::join(0, &zero, &row_ptr);
        sparserow = row_ptr.clone(); 
        sparseval_out.insert(t, sparseval.clone());
        sparserow_out.insert(t, sparserow.clone());
        sparsecol_out.insert(t, sparsecol.clone());

         new_idxsel = find_unique(&cvec, neuron_size);
        if yslicidx > 0 {
            yslicidx -= 1;
            new_idxsel = arrayfire::join(0, &new_idxsel, &output_idxsel);
        }

    }


    let w_end_index = Wdims0 as i32 - 1;
    *Wseqs = [arrayfire::Seq::new(0, (Wdims0 - 1) as i32, 1)];
    let Hstart: i32 = w_end_index + 1; 
    let Hend = Hstart + (netdata.active_size as i32) - 1;
    *Hseqs = [arrayfire::Seq::new(Hstart, Hend, 1)];

}









/// Forward pass through spiking neural network (LIF).
pub fn state_space_forward_batch(
    netdata: &NetworkMetadata,             // Neural Network Metadata
    X: &af::Array<f32>,                   // input matrix
    WRowIdxCSR: &af::Array<i32>,          // Row sparse matrix of the weighted adjacency matrix
    WColIdx: &af::Array<i32>,             // Column sparse matrix of the weighted adjacency matrix
    Wseqs: &[af::Seq<i32>; 1],            // Indexes of the weight parameters
    Hseqs: &[af::Seq<i32>; 1],            // index range for bias values in `network_params`
    network_params: &af::Array<f32>,      // all trainable parameters as one array
    Z: &mut af::Array<f32>,               // output membrane potential states [neuron_size x batch_size x time_steps]
    Q: &mut af::Array<f32>,               // output spike mask states [neuron_size x batch_size x time_steps]
) {
    // Parameter
    let neuron_size = netdata.neuron_size;
    let input_size  = netdata.input_size;
    let batch_size  = netdata.batch_size;
    let time_steps: u64  = Z.dims()[2];  // number of time steps

    // LIF neuron parameters ()
    let tau_m    = 50.0_f32;    // membrane time constant
    let v_th     = 0.5_f32;       // firing threshold
    let v_reset: f32  = 0.00_f32;     // reset potential after spike (er)
    let dt       = 1.0_f32;     // length time step  ( 1ms )

    // Prepare weight matrix and bias vector
    let W_values = af::index(network_params, Wseqs);       // weight values (length = number of nonzero connections)
    let W = af::sparse::<f32>(neuron_size, neuron_size, &W_values, WRowIdxCSR, WColIdx, af::SparseFormat::CSR);
    //WRowIdxCSR marks the start of each row in the W_values array.
    //WColIdx lists, for each nonzero, which column it belongs to.
    let H: arrayfire::Array<f32> = af::index(network_params, Hseqs);                              // bias vector 
//     let (h_min, _) = af::min_all(&H);
// let (h_max, _) = af::max_all(&H);
// println!("bias range: [{:.3}, {:.3}] mV", h_min, h_max);

    // Initialize previous state (V_prev for membrane potential, Q_prev for spike )
    let mut V_prev = af::constant::<f32>(0.0, af::Dim4::new(&[neuron_size, batch_size, 1, 1]));
    let mut Q_prev = af::constant::<f32>(0.0, af::Dim4::new(&[neuron_size, batch_size, 1, 1]));

    let mut input_current: arrayfire::Array<f32> = af::constant::<f32>(0.0, af::Dim4::new(&[neuron_size, batch_size, 1, 1]));
    // temporary value for input 
    let input_seq = af::Seq::new(0.0f32, (input_size - 1) as f32, 1.0f32);
    // postion of input_current 
    
    let x_slices = X.dims()[2];  // traj_size of x  
    let single_input = x_slices <= 1;

    // Loop over each time step
    for t in 0..time_steps {
        if !single_input {
            // If X has multiple slices (time-varying input), use the t-th slice
            let X_t = af::slice(X, t as i64);  
            // Reset input_current 
            af::assign_seq(&mut input_current, &[input_seq, af::Seq::default()], &X_t);
            af::sync(0);  
        } else if t == 0 {
            // If only one input slice is provided
            let X0 = if x_slices == 1 {
                af::slice(X, 0)  // single slice
            } else {
                X.clone()        // input is 2D
            };
            af::assign_seq(&mut input_current, &[input_seq, af::Seq::default()], &X0);
            af::sync(0);
        }

        // Wighted input from spikes: I_syn = W * Q_prev
        let mut I_syn = af::matmul(&W, &Q_prev, af::MatProp::NONE, af::MatProp::NONE);
        // Add bias current: I_syn += H ]
        println!("I_syn dims {:?}", I_syn.dims());   // [neu, B, 1, 1]
        println!("H     dims {:?}", H.dims());       // [neu, 1, 1, 1]

        I_syn = af::add(&I_syn, &H, false);

        // // Add external input current for input neurons: I_syn += input_current
         I_syn = af::add(&I_syn, &input_current, false);

        // Membrane Potential  (LIF)
        //  decay term: - (V_prev / tau_m)
        let decay = af::mul(&V_prev, &af::constant::<f32>(-1.0 / tau_m, V_prev.dims()), false);
        // decay + I_syn
        let dv = af::add(&decay, &I_syn, false);
        // new voltage(membrance potential): V_prop = V_prev + decay + I_syn * dt
        let V_prop = af::add(&V_prev, &af::mul(&dv, &af::constant::<f32>(dt, dv.dims()), false), false);

        // --- Thresholding: Determine Spikes and Reset ---
        //check V_prop >= v_th
        let spike_mask = af::ge(&V_prop, &af::constant::<f32>(v_th, V_prop.dims()), false);
        // Apply reset: if spike_mask is true, set to v_reset, else keep V_prop
        let V_next: arrayfire::Array<f32> = af::select(&af::constant::<f32>(v_reset, V_prop.dims()), &spike_mask, &V_prop);


    let zero = af::constant::<f32>(0.0, Dim4::new(&[1,1,1,1]));
    let V_next_clamped = af::maxof(&V_next, &zero, true);



        // Convert spike mask to float (0.0 or 1.0)
        let S_t = spike_mask.cast::<f32>();

        // --- Store results for this time step ---
        af::set_slice(Z, &V_next_clamped, t as i64);
        af::set_slice(Q, &S_t, t as i64);

        // --- Prepare for next iteration ---
        V_prev = V_next_clamped;   // membrane potential carries to next step
        Q_prev = S_t;      // spikes at this step become input for next step
        
    }
    
}



    /// Backward pass through spiking neural network (LIF) using surrogate gradients.
    pub fn state_space_backward_batch(
        netdata: &NetworkMetadata,
        X: &Array<f32>,
        network_params: &Array<f32>,
        Z: &Array<f32>,
        Q: &Array<f32>,
        Y: &Array<f32>,
        loss_grad: impl Fn(&arrayfire::Array<f32>, &arrayfire::Array<f32>) -> arrayfire::Array<f32>,
        neuron_idx: &Array<i32>,
        idxsel_out: &nohash_hasher::IntMap<i64, Array<i32>>,
        valsel_out: &nohash_hasher::IntMap<i64, Array<i32>>,
        cvec_out: &nohash_hasher::IntMap<i64, Array<i32>>,
        dXsel_out: &nohash_hasher::IntMap<i64, Array<i32>>,
        nrows_out: &nohash_hasher::IntMap<i64, u64>,
        sparseval_out: &nohash_hasher::IntMap<i64, Array<i32>>,
        sparserow_out: &nohash_hasher::IntMap<i64, Array<i32>>,
        sparsecol_out: &nohash_hasher::IntMap<i64, Array<i32>>,
        Hidxsel_out: &nohash_hasher::IntMap<i64, Array<i32>>,
    
        grad: &mut Array<f32>,

    ) {
        let neuron_size = netdata.neuron_size;
        let input_size  = netdata.input_size;
        let output_size = netdata.output_size;
        let proc_num    = netdata.proc_num;
        let batch_size  = netdata.batch_size;
        let Zslices = Z.dims()[2];      // number of time slices in internal state
        let Xslices = X.dims()[2];      // number of time slices in external input

        *grad = arrayfire::constant::<f32>(0.0, network_params.dims());
        let active_size = neuron_idx.dims()[0];
        let idxsel = arrayfire::rows(neuron_idx,
                        (active_size - output_size) as i64,
                        (active_size - 1) as i64);

        let Qslices = Q.dims()[2];
        let Yslices = Y.dims()[2];
        let mut idxrs = arrayfire::Indexer::default();
        let batch_seq = Seq::new(0.0, (batch_size - 1) as f32, 1.0);
        let mut proc_seq: Seq<f32>  = Seq::new((proc_num - 1) as f32, (Qslices - 1) as f32, 1.0);
        idxrs.set_index(&idxsel, 0, None);
        idxrs.set_index(&batch_seq, 1, None);
        idxrs.set_index(&proc_seq, 2, None);
        let Yhat = arrayfire::index_gen(Q, idxrs);
        
        drop(idxsel);  
        // Compute loss gradient w.r.t. output (error at output neurons)
        let total_error = loss_grad(&Yhat, Y);
        let mut yslicidx = (Yslices - 1) as i64;
        let mut error = arrayfire::slice(&total_error, yslicidx);  // error for the last slice
        let one_val = arrayfire::constant::<f32>(1.0, Dim4::new(&[1,1,1,1]));  // constant 1.0 array
        let state_dims = Dim4::new(&[neuron_size, batch_size, 1, 1]);
        let input_range = &[ Seq::new(0.0, (input_size - 1) as f32, 1.0),  // range covering input indices
                            Seq::default() ];  // (Seq::default for full span of second dim)

        let mut Xtemp  = arrayfire::slice(Z, 0);                 
        let mut dX     = arrayfire::constant::<f32>(0.0, Dim4::new(&[1,1,1,1]));  
        let mut tempdX = arrayfire::constant::<f32>(0.0, Dim4::new(&[1,1,1,1]));
        let mut tempW  = arrayfire::constant::<f32>(0.0, Dim4::new(&[1,1,1,1]));
        let mut tempgW = arrayfire::constant::<f32>(0.0, Dim4::new(&[1,1,1,1]));
        let mut inx    = arrayfire::constant::<f32>(0.0, state_dims);
        let mut tempx  = arrayfire::slice(X, 0);

            for i in (0..Zslices as i64).rev() {
                proc_seq = arrayfire::Seq::new(i as f32, i as f32, 1.0);
                let mut idxrs = arrayfire::Indexer::default();
                idxrs.set_index(&idxsel_out[&i], 0, None);    
                idxrs.set_index(&batch_seq, 1, None);         
                idxrs.set_index(&proc_seq, 2, None);  
                Xtemp = arrayfire::index_gen(Z, idxrs);    
                    // 2. Compute surrogate derivative for these neurons: σ'(Xtemp) = σ(Xtemp) * (1 - σ(Xtemp))
            let sigma = arrayfire::sigmoid(&Xtemp);
            let one_minus_sigma: Array<f32> = arrayfire::sub(&arrayfire::constant::<f32>(1.0, sigma.dims()), &sigma, false);
            dX = arrayfire::mul(&sigma, &one_minus_sigma, false);

            drop(Xtemp);  // free Xtemp now that dX is obtained


            dX = arrayfire::mul(&dX, &error, false);

            let tempgH = arrayfire::lookup(grad, &Hidxsel_out[&i], 0) 
                    + arrayfire::sum(&dX, 1);  
            let mut idxrs = arrayfire::Indexer::default();
                    idxrs.set_index(&Hidxsel_out[&i], 0, None);


            arrayfire::assign_gen(grad, &idxrs, &tempgH);   // bug 
            drop(tempgH);
                
                
            let mut idxrs = arrayfire::Indexer::default();
            idxrs.set_index(&dXsel_out[&i], 0, None);

            idxrs.set_index(&batch_seq, 1, None);
            
            tempdX = arrayfire::index_gen(&dX, idxrs);

            inx = arrayfire::constant::<f32>(0.0, state_dims);
            if i > 0 {
                inx = arrayfire::slice(Q, i - 1);
            }
            if Xslices > 1 {
                tempx = arrayfire::slice(X, i);
                arrayfire::assign_seq(&mut inx, input_range, &tempx);
                drop(tempx);
            } else {
                arrayfire::assign_seq(&mut inx, input_range, &X);
            }

            let mut idxrs = arrayfire::Indexer::default();
            idxrs.set_index(&cvec_out[&i], 0, None);
            idxrs.set_index(&batch_seq, 1, None);
            let temp_inx = arrayfire::index_gen(&inx, idxrs);
            drop(inx);  
            tempgW = arrayfire::mul(&tempdX, &temp_inx, false);

            drop(temp_inx);
            tempgW = arrayfire::sum(&tempgW, 1) + arrayfire::lookup(grad, &valsel_out[&i], 0);
            let mut idxrs = arrayfire::Indexer::default();
            idxrs.set_index(&valsel_out[&i], 0, None);
            arrayfire::assign_gen(grad, &idxrs, &tempgW);
            drop(tempgW);


            tempW = arrayfire::lookup(network_params, &sparseval_out[&i], 0);
            tempW = arrayfire::sparse::<f32>(
                        nrows_out[&i],              // number of source neurons (rows)
                        dX.dims()[0],               // number of target neurons (cols) = len(dX) for this time slice
                        &tempW, 
                        &sparserow_out[&i],
                        &sparsecol_out[&i],
                                arrayfire::SparseFormat::CSR);
    
            error = arrayfire::matmul(&tempW, &dX, arrayfire::MatProp::NONE, arrayfire::MatProp::NONE);
            drop(tempW);

            if yslicidx > 0 {
                yslicidx -= 1;
                let prev_error = arrayfire::slice(&total_error, yslicidx);

                error = arrayfire::join(0, &error, &prev_error);
            }

            }


    }
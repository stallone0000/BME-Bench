fn calculate_q_for_current_cell (log_loss_vec: &Vec<f32>, min_clus: usize) -> (Vec<f32>, f32){

    let q_sum: f32;
    let mut q_vec = vec![];
    let log_winner_cluster_loss = -log_loss_vec[min_clus];

    let mut log_loss_winner_sub_current = vec![];
    for (index, log_loss) in log_loss_vec.iter().enumerate() {
        if index != min_clus {
            log_loss_winner_sub_current.push(25.0 * (log_winner_cluster_loss + log_loss));
        }
        else {
            log_loss_winner_sub_current.push(0.0);
        }
    }
    let q_denom = log_sum_exp(&log_loss_winner_sub_current);

    for (_index, log_loss) in log_loss_vec.iter().enumerate() {
        let q_for_cluster = ((2.0 * 25.0 * log_winner_cluster_loss) - ((25.0 + 2.0) * -log_loss)) - (2.0 * q_denom);
        q_vec.push(q_for_cluster);
    }

    q_sum = log_sum_exp(&q_vec);
    (q_vec, q_sum)
}

fn update_final_with_lock(loci: usize, sums: &Vec<Vec<f32>>, denoms: &Vec<Vec<f32>>, cluster_centers: &mut Vec<Vec<f32>>, locked_cluster_centers: &Vec<usize>) {
    for locus in 0..loci {
        for cluster in 0..sums.len() {
            if locked_cluster_centers.contains(&cluster) {
                continue;
            }
            let update = sums[cluster][locus]/denoms[cluster][locus];
            cluster_centers[cluster][locus] = update.min(0.99).max(0.01);
        }
    }
}

fn binomial_loss_with_min_index(cell_data: &CellData, cluster_centers: &Vec<Vec<f32>>, log_prior: f32) -> (Vec<f32>, usize) {
    let mut log_probabilities: Vec<f32> = Vec::new();
    let mut min_log: f32 = f32::MIN;
    let mut min_index: usize = 0;
    for (cluster, center) in cluster_centers.iter().enumerate() {
        log_probabilities.push(log_prior);
        for (locus_index, locus) in cell_data.loci.iter().enumerate() {
            log_probabilities[cluster] += cell_data.log_binomial_coefficient[locus_index] +
                (cell_data.alt_counts[locus_index] as f32) * center[*locus].ln() +
                (cell_data.ref_counts[locus_index] as f32) * (1.0 - center[*locus]).ln();
        }
        if log_probabilities[cluster] > min_log {
            min_log = log_probabilities[cluster];
            min_index = cluster;
        }
    }
    (log_probabilities, min_index)
}

fn log_sum_exp(p: &Vec<f32>) -> f32{
    let max_p: f32 = p.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let sum_rst: f32 = p.iter().map(|x| (x - max_p).exp()).sum();
    max_p + sum_rst.ln()
}
fn normalize_in_log_with_temp(log_probs: &Vec<f32>, temp: f32) -> Vec<f32> {
    let mut normalized_probabilities: Vec<f32> = Vec::new();
    let mut new_log_probs: Vec<f32> = Vec::new();
    for log_prob in log_probs {
        new_log_probs.push(log_prob/temp);
    }
    let sum = log_sum_exp(&new_log_probs);
    for i in 0..log_probs.len() {
        normalized_probabilities.push((new_log_probs[i]-sum).exp());
    }
    normalized_probabilities
}

fn reset_sums_denoms(loci: usize, sums: &mut Vec<Vec<f32>>,
    denoms: &mut Vec<Vec<f32>>, num_clusters: usize) {
    for cluster in 0..num_clusters {
        for index in 0..loci {
            sums[cluster][index] = 1.0;
            denoms[cluster][index] = 2.0;
        }
    }
}


fn update_centers_average(sums: &mut Vec<Vec<f32>>, denoms: &mut Vec<Vec<f32>>, cell: &CellData, probabilities: &Vec<f32>) {
    for locus in 0..cell.loci.len() {
        for (cluster, _probability) in probabilities.iter().enumerate() {
            sums[cluster][cell.loci[locus]] += probabilities[cluster] * (cell.alt_counts[locus] as f32);
            denoms[cluster][cell.loci[locus]] += probabilities[cluster] * ((cell.alt_counts[locus] + cell.ref_counts[locus]) as f32);
        }
    }
}

struct CellData {
    allele_fractions: Vec<f32>,
    log_binomial_coefficient: Vec<f32>,
    alt_counts: Vec<u32>,
    ref_counts: Vec<u32>,
    loci: Vec<usize>,
    total_alleles: f32,
}

impl CellData {
    fn new() -> CellData {
        CellData{
            allele_fractions: Vec::new(),
            log_binomial_coefficient: Vec::new(),
            alt_counts: Vec::new(),
            ref_counts: Vec::new(),
            loci: Vec::new(),
            total_alleles: 0.0,
        }
    }
}


use std::io::{Read, Write};

fn main() {
    let sizes: Vec<usize> = std::env::args().skip(1).map(|s| s.parse().unwrap()).collect();
    let (n,k,loci) = (sizes[0],sizes[1],sizes[2]);
    let mut raw = Vec::new();
    std::io::stdin().read_to_end(&mut raw).unwrap();
    let (alt,rest) = raw.split_at(n*loci);
    let (reference,rest) = rest.split_at(n*loci);
    let (flags,rest) = rest.split_at(k);
    let locked: Vec<usize> = (0..k).filter(|&i| flags[i] == 1).collect();
    let vals: Vec<f32> = rest.chunks_exact(4).map(|s| f32::from_le_bytes(s.try_into().unwrap())).collect();
    let (reliability,profiles) = vals.split_at(n);
    let mut centers: Vec<Vec<f32>> = profiles.chunks_exact(loci).map(|s| s.to_vec()).collect();
    let mut data = Vec::new();
    for i in 0..n {
        let mut cell = CellData::new();
        for j in 0..loci {
            let a = alt[i*loci+j] as u32;
            let r = reference[i*loci+j] as u32;
            if a+r == 0 {continue;}
            cell.loci.push(j);
            cell.alt_counts.push(a);
            cell.ref_counts.push(r);
            cell.allele_fractions.push(a as f32 / (a+r) as f32);
            let mut coeff = 0.0;
            for h in 1..=a {coeff += (((r+h) as f32)/(h as f32)).ln();}
            cell.log_binomial_coefficient.push(coeff);
            cell.total_alleles += (a+r) as f32;
        }
        data.push(cell);
    }
    let mut sums = vec![vec![0.0; loci]; k];
    let mut denoms = sums.clone();
    let log_prior = (1.0/k as f32).ln();
    let mut labels = vec![0u8; n];
    for step in 0..3 {
        reset_sums_denoms(loci, &mut sums, &mut denoms, k);
        for (i,cell) in data.iter().enumerate() {
            let (scores, winner) = binomial_loss_with_min_index(cell, &centers, log_prior);
            labels[i] = winner as u8;
            let (q,total) = calculate_q_for_current_cell(&scores, winner);
            let logits = q.iter().map(|x| x-total).collect();
            let temp = if step == 2 {1.0} else {(cell.total_alleles / (0.5 * 2.0f32.powi(step))).max(1.0)};
            let mut probabilities = normalize_in_log_with_temp(&logits, temp);
            for p in &mut probabilities {*p *= reliability[i];}
            update_centers_average(&mut sums, &mut denoms, cell, &probabilities);
        }
        update_final_with_lock(loci, &sums, &denoms, &mut centers, &locked);
    }
    let mut out = std::io::BufWriter::new(std::io::stdout().lock());
    out.write_all(&labels).unwrap();
    for &v in sums.iter().chain(&denoms).flatten() {
        out.write_all(&v.to_le_bytes()).unwrap();
    }
}

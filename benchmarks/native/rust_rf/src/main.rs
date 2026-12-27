use std::env;
use std::fs::{self, File};
use std::io::{Read, Write};
use std::process;
use std::thread;
use std::time::Instant;

const SPLITMIX_GAMMA: u64 = 11_400_714_819_323_198_485;

#[derive(Clone, Copy)]
struct Config {
    trees: usize,
    max_features: usize,
    max_depth: usize,
    min_samples_split: usize,
    min_samples_leaf: usize,
    bootstrap: bool,
    sample_fraction: f64,
    seed: u64,
    threads: usize,
}

struct Rng {
    state: u64,
}

impl Rng {
    fn seeded(seed: u64) -> Self {
        Rng { state: seed }
    }

    #[inline]
    fn next(&mut self) -> u64 {
        self.state = self.state.wrapping_add(SPLITMIX_GAMMA);
        splitmix_mix(self.state)
    }

    #[inline]
    fn below(&mut self, n: u64) -> u64 {
        let skip = (u64::MAX - n + 1) % n;
        loop {
            let x = self.next();
            if x >= skip {
                return x % n;
            }
        }
    }

    fn shuffle<T>(&mut self, xs: &mut [T]) {
        let mut i = xs.len();
        while i > 1 {
            let j = self.below(i as u64) as usize;
            i -= 1;
            if j != i {
                xs.swap(i, j);
            }
        }
    }
}

#[inline]
fn splitmix_mix(z: u64) -> u64 {
    let z = (z ^ (z >> 30)).wrapping_mul(13_787_848_793_156_543_929);
    let z = (z ^ (z >> 27)).wrapping_mul(10_723_151_780_598_845_931);
    z ^ (z >> 31)
}

#[inline]
fn f64_sort_key(value: f64) -> u64 {
    let bits = value.to_bits();
    let magnitude = bits & 0x7FFF_FFFF_FFFF_FFFF;
    if magnitude == 0 {
        return 0x8000_0000_0000_0000;
    }
    if (bits >> 63) != 0 {
        !bits
    } else {
        bits ^ 0x8000_0000_0000_0000
    }
}

#[derive(Clone, Copy)]
struct Observation {
    key: u64,
    value: f64,
    row: u64,
}

const LEAF_FEATURE: u32 = u32::MAX;

#[derive(Clone, Copy)]
struct Node {
    threshold: f64,
    feature: u32,
    left: u32,
    right: u32,
    value_offset: u32,
}

struct Tree {
    nodes: Vec<Node>,
    values: Vec<f64>,
}

struct Scratch {
    observations: Vec<Observation>,
    observations_tmp: Vec<Observation>,
    radix_counts: Vec<usize>,
    feature_order: Vec<usize>,
    left_counts: Vec<u64>,
    totals: Vec<u64>,
}

impl Scratch {
    fn new(max_samples: usize, columns: usize, n_classes: usize) -> Self {
        Scratch {
            observations: Vec::with_capacity(max_samples),
            observations_tmp: Vec::with_capacity(max_samples),
            radix_counts: Vec::with_capacity(1 << 11),
            feature_order: Vec::with_capacity(columns),
            left_counts: vec![0; n_classes],
            totals: vec![0; n_classes],
        }
    }
}

fn bootstrap_sample_count(rows: usize, config: Config) -> usize {
    if !config.bootstrap {
        return rows;
    }
    let scaled = ((rows as f64) * config.sample_fraction).floor() as usize;
    scaled.clamp(1, rows)
}

fn draw_bag(rows: usize, config: Config, rng: &mut Rng) -> Vec<u64> {
    let mut indices = Vec::with_capacity(bootstrap_sample_count(rows, config));
    if config.bootstrap {
        let sample_count = bootstrap_sample_count(rows, config);
        for _ in 0..sample_count {
            indices.push(rng.below(rows as u64));
        }
    } else {
        for row in 0..rows {
            indices.push(row as u64);
        }
    }
    indices
}

#[inline]
fn threshold_between(low: f64, high: f64) -> f64 {
    low * 0.5 + high * 0.5
}

#[inline]
fn leaf_node(value_offset: usize) -> Node {
    Node {
        threshold: 0.0,
        feature: LEAF_FEATURE,
        left: 0,
        right: 0,
        value_offset: value_offset as u32,
    }
}

#[inline]
fn internal_node(feature: usize, threshold: f64, left: usize, right: usize) -> Node {
    Node {
        threshold,
        feature: feature as u32,
        left: left as u32,
        right: right as u32,
        value_offset: 0,
    }
}

const RADIX_BITS: u64 = 11;
const RADIX_SIZE: usize = 1 << RADIX_BITS as usize;
const RADIX_MASK: u64 = RADIX_SIZE as u64 - 1;
const RADIX_THRESHOLD: usize = 2048;

fn radix_sort_observations(
    observations: &mut Vec<Observation>,
    tmp: &mut Vec<Observation>,
    counts: &mut Vec<usize>,
) {
    let n = observations.len();
    if n < RADIX_THRESHOLD {
        observations.sort_unstable_by(|a, b| {
            a.key.cmp(&b.key).then_with(|| a.row.cmp(&b.row))
        });
        return;
    }
    tmp.resize(
        n,
        Observation {
            key: 0,
            value: 0.0,
            row: 0,
        },
    );
    if counts.len() < RADIX_SIZE {
        counts.resize(RADIX_SIZE, 0);
    }
    let mut src: &mut [Observation] = observations.as_mut_slice();
    let mut dst: &mut [Observation] = tmp.as_mut_slice();
    for pass in 0..6u64 {
        let shift = pass * RADIX_BITS;
        counts.fill(0);
        for item in src.iter() {
            counts[((item.key >> shift) & RADIX_MASK) as usize] += 1;
        }
        let mut total = 0usize;
        for count in counts.iter_mut().take(RADIX_SIZE) {
            let value = *count;
            *count = total;
            total += value;
        }
        for item in src.iter() {
            let bucket = ((item.key >> shift) & RADIX_MASK) as usize;
            let position = counts[bucket];
            dst[position] = *item;
            counts[bucket] = position + 1;
        }
        std::mem::swap(&mut src, &mut dst);
    }
    let mut start = 0usize;
    while start < n {
        let key = observations[start].key;
        let mut end = start + 1;
        while end < n && observations[end].key == key {
            end += 1;
        }
        if end - start > 1 && !(start == 0 && end == n) {
            observations[start..end].sort_unstable_by_key(|item| item.row);
        }
        start = end;
    }
}

fn fill_observations(
    scratch: &mut Scratch,
    features: &[f64],
    feature: usize,
    columns: usize,
    indices: &[u64],
) {
    scratch.observations.clear();
    for &row in indices {
        let index = row as usize;
        let value = features[index * columns + feature];
        scratch.observations.push(Observation {
            key: f64_sort_key(value),
            value,
            row,
        });
    }
    radix_sort_observations(
        &mut scratch.observations,
        &mut scratch.observations_tmp,
        &mut scratch.radix_counts,
    );
}

fn build_classifier_node(
    features: &[f64],
    labels: &[u64],
    columns: usize,
    n_classes: usize,
    indices: &mut [u64],
    depth: usize,
    config: Config,
    rng: &mut Rng,
    tree: &mut Tree,
    scratch: &mut Scratch,
) -> usize {
    let samples = indices.len();
    for value in scratch.totals.iter_mut() {
        *value = 0;
    }
    for &row in indices.iter() {
        let label = labels[row as usize] as usize;
        scratch.totals[label] += 1;
    }

    let min_leaf = config.min_samples_leaf as u64;
    let depth_reached = config.max_depth > 0 && depth >= config.max_depth;
    let too_small = samples < config.min_samples_split
        || (samples as u64) < min_leaf * 2;
    let pure = scratch.totals[labels[indices[0] as usize] as usize] as usize == samples;
    if pure || depth_reached || too_small {
        let offset = tree.values.len();
        let total_f = samples as f64;
        for &count in scratch.totals.iter().take(n_classes) {
            tree.values.push(count as f64 / total_f);
        }
        tree.nodes.push(leaf_node(offset));
        return tree.nodes.len() - 1;
    }

    scratch.feature_order.clear();
    for feature in 0..columns {
        scratch.feature_order.push(feature);
    }
    rng.shuffle(&mut scratch.feature_order);
    let candidates = if config.max_features == 0 || config.max_features >= columns {
        columns
    } else {
        config.max_features
    };

    let samples_f = samples as f64;
    let mut parent_score = 0.0;
    for &count in scratch.totals.iter().take(n_classes) {
        let value = count as f64;
        parent_score += value * value / samples_f;
    }
    let mut best_score = parent_score;
    let mut best_feature = 0usize;
    let mut best_threshold = 0.0;
    let mut found = false;

    for candidate in 0..candidates {
        let feature = scratch.feature_order[candidate];
        fill_observations(scratch, features, feature, columns, indices);
        for value in scratch.left_counts.iter_mut() {
            *value = 0;
        }
        let mut left_sq = 0.0f64;
        let mut right_sq = 0.0f64;
        for class_index in 0..n_classes {
            let total = scratch.totals[class_index] as f64;
            right_sq += total * total;
        }
        for position in 0..(samples - 1) {
            let value = scratch.observations[position].value;
            let row = scratch.observations[position].row;
            let label = labels[row as usize] as usize;
            let before = scratch.left_counts[label];
            let after = before + 1;
            scratch.left_counts[label] = after;
            let before_f = before as f64;
            let after_f = after as f64;
            left_sq += after_f * after_f - before_f * before_f;
            let right_before = (scratch.totals[label] - before) as f64;
            let right_after = (scratch.totals[label] - after) as f64;
            right_sq += right_after * right_after - right_before * right_before;
            let next_value = scratch.observations[position + 1].value;
            if value == next_value {
                continue;
            }
            let left = position + 1;
            let right = samples - left;
            if (left as u64) < min_leaf || (right as u64) < min_leaf {
                continue;
            }
            let left_f = left as f64;
            let right_f = right as f64;
            let score = left_sq / left_f + right_sq / right_f;
            if score > best_score {
                best_score = score;
                best_feature = feature;
                best_threshold = threshold_between(value, next_value);
                found = true;
            }
        }
    }

    if !found {
        let offset = tree.values.len();
        let total_f = samples as f64;
        for &count in scratch.totals.iter().take(n_classes) {
            tree.values.push(count as f64 / total_f);
        }
        tree.nodes.push(leaf_node(offset));
        return tree.nodes.len() - 1;
    }

    let mut left_pos = 0usize;
    for index in 0..samples {
        let row = indices[index];
        let value = features[(row as usize) * columns + best_feature];
        if value <= best_threshold {
            indices.swap(left_pos, index);
            left_pos += 1;
        }
    }

    let node_id = tree.nodes.len();
    tree.nodes.push(leaf_node(0));
    let (left_slice, right_slice) = indices.split_at_mut(left_pos);
    let left_id = build_classifier_node(
        features, labels, columns, n_classes, left_slice, depth + 1, config, rng, tree, scratch,
    );
    let right_id = build_classifier_node(
        features, labels, columns, n_classes, right_slice, depth + 1, config, rng, tree, scratch,
    );
    tree.nodes[node_id] = internal_node(best_feature, best_threshold, left_id, right_id);
    node_id
}

fn fit_classifier_tree(
    features: &[f64],
    labels: &[u64],
    columns: usize,
    n_classes: usize,
    rows: usize,
    config: Config,
    seed: u64,
) -> Tree {
    let mut rng = Rng::seeded(seed);
    let mut indices = draw_bag(rows, config, &mut rng);
    let mut tree = Tree {
        nodes: Vec::new(),
        values: Vec::new(),
    };
    let max_samples = bootstrap_sample_count(rows, config);
    let mut scratch = Scratch::new(max_samples, columns, n_classes);
    build_classifier_node(
        features,
        labels,
        columns,
        n_classes,
        &mut indices,
        0,
        config,
        &mut rng,
        &mut tree,
        &mut scratch,
    );
    tree
}

fn validate_features(features: &[f64], rows: usize, columns: usize) -> Result<(), String> {
    if rows == 0 {
        return Err("no rows".into());
    }
    if columns == 0 {
        return Err("no features".into());
    }
    if features.len() != rows * columns {
        return Err("shape mismatch".into());
    }
    if !features.iter().all(|v| v.is_finite()) {
        return Err("non-finite feature".into());
    }
    Ok(())
}

fn fit_classifier(
    features: &[f64],
    labels: &[u64],
    rows: usize,
    columns: usize,
    n_classes: usize,
    config: Config,
) -> Result<Vec<Tree>, String> {
    validate_features(features, rows, columns)?;
    if labels.len() != rows {
        return Err("label length mismatch".into());
    }
    if n_classes < 2 || labels.iter().any(|&l| l >= n_classes as u64) {
        return Err("invalid labels".into());
    }
    let trees = Vec::with_capacity(config.trees);
    if config.threads <= 1 {
        let mut rng = Rng::seeded(config.seed);
        let max_samples = bootstrap_sample_count(rows, config);
        let mut scratch = Scratch::new(max_samples, columns, n_classes);
        let mut trees = trees;
        for _ in 0..config.trees {
            let mut indices = draw_bag(rows, config, &mut rng);
            let mut tree = Tree {
                nodes: Vec::new(),
                values: Vec::new(),
            };
            build_classifier_node(
                features,
                labels,
                columns,
                n_classes,
                &mut indices,
                0,
                config,
                &mut rng,
                &mut tree,
                &mut scratch,
            );
            trees.push(tree);
        }
        Ok(trees)
    } else {
        let threads = config.threads.min(config.trees.max(1));
        let mut parts: Vec<Vec<(usize, Tree)>> = Vec::with_capacity(threads);
        thread::scope(|scope| {
            let mut handles = Vec::with_capacity(threads);
            for worker in 0..threads {
                handles.push(scope.spawn(move || {
                    let mut local = Vec::new();
                    let mut tree_index = worker;
                    while tree_index < config.trees {
                        let seed = config.seed + tree_index as u64;
                        let tree = fit_classifier_tree(
                            features,
                            labels,
                            columns,
                            n_classes,
                            rows,
                            config,
                            seed,
                        );
                        local.push((tree_index, tree));
                        tree_index += threads;
                    }
                    local
                }));
            }
            for handle in handles {
                parts.push(handle.join().unwrap());
            }
        });
        let mut ordered: Vec<Option<Tree>> = (0..config.trees).map(|_| None).collect();
        for part in parts {
            for (index, tree) in part {
                ordered[index] = Some(tree);
            }
        }
        Ok(ordered.into_iter().map(|t| t.unwrap()).collect())
    }
}

fn prepare_regression_node(targets: &[f64], indices: &[u64]) -> (f64, f64, f64) {
    let samples_f = indices.len() as f64;
    let mut sum = 0.0;
    for &row in indices {
        sum += targets[row as usize];
    }
    let mean = sum / samples_f;
    let mut centered_sum = 0.0;
    let mut centered_sq = 0.0;
    for &row in indices {
        let delta = targets[row as usize] - mean;
        centered_sum += delta;
        centered_sq += delta * delta;
    }
    (mean, centered_sum, centered_sq)
}

fn build_regressor_node(
    features: &[f64],
    targets: &[f64],
    columns: usize,
    indices: &[u64],
    depth: usize,
    config: Config,
    rng: &mut Rng,
    tree: &mut Tree,
    scratch: &mut Scratch,
) -> usize {
    let samples = indices.len();
    let (mean, centered_sum, centered_sq) = prepare_regression_node(targets, indices);
    let min_leaf = config.min_samples_leaf as u64;
    let depth_reached = config.max_depth > 0 && depth >= config.max_depth;
    let too_small = samples < config.min_samples_split || (samples as u64) < min_leaf * 2;
    if centered_sq <= 0.0 || depth_reached || too_small {
        let offset = tree.values.len();
        tree.values.push(mean);
        tree.nodes.push(leaf_node(offset));
        return tree.nodes.len() - 1;
    }

    scratch.feature_order.clear();
    for feature in 0..columns {
        scratch.feature_order.push(feature);
    }
    rng.shuffle(&mut scratch.feature_order);
    let candidates = if config.max_features == 0 || config.max_features >= columns {
        columns
    } else {
        config.max_features
    };

    let mut best_error = centered_sq;
    let mut best_feature = 0usize;
    let mut best_threshold = 0.0;
    let mut found = false;

    for candidate in 0..candidates {
        let feature = scratch.feature_order[candidate];
        fill_observations(scratch, features, feature, columns, indices);
        let mut left_sum = 0.0;
        let mut left_sq = 0.0;
        for position in 0..(samples - 1) {
            let value = scratch.observations[position].value;
            let row = scratch.observations[position].row;
            let delta = targets[row as usize] - mean;
            left_sum += delta;
            left_sq += delta * delta;
            let next_value = scratch.observations[position + 1].value;
            if value == next_value {
                continue;
            }
            let left = position + 1;
            let right = samples - left;
            if (left as u64) < min_leaf || (right as u64) < min_leaf {
                continue;
            }
            let left_f = left as f64;
            let right_f = right as f64;
            let right_sum = centered_sum - left_sum;
            let right_sq = centered_sq - left_sq;
            let error = left_sq - left_sum * left_sum / left_f + right_sq
                - right_sum * right_sum / right_f;
            if error < best_error {
                best_error = error;
                best_feature = feature;
                best_threshold = threshold_between(value, next_value);
                found = true;
            }
        }
    }

    if !found {
        let offset = tree.values.len();
        tree.values.push(mean);
        tree.nodes.push(leaf_node(offset));
        return tree.nodes.len() - 1;
    }

    let mut left_indices = Vec::with_capacity(samples);
    let mut right_indices = Vec::with_capacity(samples);
    for &row in indices {
        let value = features[(row as usize) * columns + best_feature];
        if value <= best_threshold {
            left_indices.push(row);
        } else {
            right_indices.push(row);
        }
    }
    let node_id = tree.nodes.len();
    tree.nodes.push(leaf_node(0));
    let left_id = build_regressor_node(
        features,
        targets,
        columns,
        &left_indices,
        depth + 1,
        config,
        rng,
        tree,
        scratch,
    );
    let right_id = build_regressor_node(
        features,
        targets,
        columns,
        &right_indices,
        depth + 1,
        config,
        rng,
        tree,
        scratch,
    );
    tree.nodes[node_id] = internal_node(best_feature, best_threshold, left_id, right_id);
    node_id
}

fn fit_regressor_tree(
    features: &[f64],
    targets: &[f64],
    columns: usize,
    rows: usize,
    config: Config,
    seed: u64,
) -> Tree {
    let mut rng = Rng::seeded(seed);
    let indices = draw_bag(rows, config, &mut rng);
    let mut tree = Tree {
        nodes: Vec::new(),
        values: Vec::new(),
    };
    let max_samples = bootstrap_sample_count(rows, config);
    let mut scratch = Scratch::new(max_samples, columns, 0);
    build_regressor_node(
        features,
        targets,
        columns,
        &indices,
        0,
        config,
        &mut rng,
        &mut tree,
        &mut scratch,
    );
    tree
}

fn fit_regressor(
    features: &[f64],
    targets: &[f64],
    rows: usize,
    columns: usize,
    config: Config,
) -> Result<Vec<Tree>, String> {
    validate_features(features, rows, columns)?;
    if targets.len() != rows {
        return Err("target length mismatch".into());
    }
    if !targets.iter().all(|v| v.is_finite()) {
        return Err("non-finite target".into());
    }
    if config.threads <= 1 {
        let mut rng = Rng::seeded(config.seed);
        let max_samples = bootstrap_sample_count(rows, config);
        let mut scratch = Scratch::new(max_samples, columns, 0);
        let mut trees = Vec::with_capacity(config.trees);
        for _ in 0..config.trees {
            let indices = draw_bag(rows, config, &mut rng);
            let mut tree = Tree {
                nodes: Vec::new(),
                values: Vec::new(),
            };
            build_regressor_node(
                features,
                targets,
                columns,
                &indices,
                0,
                config,
                &mut rng,
                &mut tree,
                &mut scratch,
            );
            trees.push(tree);
        }
        Ok(trees)
    } else {
        let threads = config.threads.min(config.trees.max(1));
        let mut parts: Vec<Vec<(usize, Tree)>> = Vec::with_capacity(threads);
        thread::scope(|scope| {
            let mut handles = Vec::with_capacity(threads);
            for worker in 0..threads {
                handles.push(scope.spawn(move || {
                    let mut local = Vec::new();
                    let mut tree_index = worker;
                    while tree_index < config.trees {
                        let seed = config.seed + tree_index as u64;
                        let tree = fit_regressor_tree(
                            features, targets, columns, rows, config, seed,
                        );
                        local.push((tree_index, tree));
                        tree_index += threads;
                    }
                    local
                }));
            }
            for handle in handles {
                parts.push(handle.join().unwrap());
            }
        });
        let mut ordered: Vec<Option<Tree>> = (0..config.trees).map(|_| None).collect();
        for part in parts {
            for (index, tree) in part {
                ordered[index] = Some(tree);
            }
        }
        Ok(ordered.into_iter().map(|t| t.unwrap()).collect())
    }
}

#[inline]
fn leaf_for(tree: &Tree, features: &[f64], row: usize, columns: usize) -> usize {
    let base = row * columns;
    let mut node_id = 0usize;
    loop {
        let node = &tree.nodes[node_id];
        if node.feature == LEAF_FEATURE {
            return node.value_offset as usize;
        }
        if features[base + node.feature as usize] <= node.threshold {
            node_id = node.left as usize;
        } else {
            node_id = node.right as usize;
        }
    }
}

fn predict_proba(
    trees: &[Tree],
    features: &[f64],
    rows: usize,
    columns: usize,
    n_classes: usize,
) -> Vec<f64> {
    validate_features(features, rows, columns).expect("invalid prediction features");
    let mut output = vec![0.0f64; rows * n_classes];
    let trees_f = trees.len() as f64;
    for row in 0..rows {
        let base = row * n_classes;
        for tree in trees {
            let offset = leaf_for(tree, features, row, columns);
            for class_index in 0..n_classes {
                output[base + class_index] += tree.values[offset + class_index];
            }
        }
        for class_index in 0..n_classes {
            output[base + class_index] /= trees_f;
        }
    }
    output
}

fn predict_proba_parallel(
    trees: &[Tree],
    features: &[f64],
    rows: usize,
    columns: usize,
    n_classes: usize,
    threads: usize,
) -> Vec<f64> {
    if threads <= 1 || rows < 4096 {
        return predict_proba(trees, features, rows, columns, n_classes);
    }
    validate_features(features, rows, columns).expect("invalid prediction features");
    let workers = threads.min(rows.max(1));
    let chunk_size = (rows + workers - 1) / workers;
    let mut parts: Vec<Vec<f64>> = Vec::with_capacity(workers);
    thread::scope(|scope| {
        let mut handles = Vec::with_capacity(workers);
        for worker in 0..workers {
            let start = worker * chunk_size;
            let end = (start + chunk_size).min(rows);
            if start >= end {
                continue;
            }
            handles.push(scope.spawn(move || {
                let count = end - start;
                let mut local = vec![0.0f64; count * n_classes];
                let trees_f = trees.len() as f64;
                for local_row in 0..count {
                    let row = start + local_row;
                    let base = local_row * n_classes;
                    for tree in trees {
                        let offset = leaf_for(tree, features, row, columns);
                        for class_index in 0..n_classes {
                            local[base + class_index] += tree.values[offset + class_index];
                        }
                    }
                    for class_index in 0..n_classes {
                        local[base + class_index] /= trees_f;
                    }
                }
                local
            }));
        }
        for handle in handles {
            parts.push(handle.join().unwrap());
        }
    });
    let mut output = Vec::with_capacity(rows * n_classes);
    for part in parts {
        output.extend(part);
    }
    output
}

fn predict_labels(probs: &[f64], rows: usize, n_classes: usize) -> Vec<u64> {
    let mut labels = Vec::with_capacity(rows);
    for row in 0..rows {
        let base = row * n_classes;
        let mut winner = 0usize;
        let mut best = probs[base];
        for class_index in 1..n_classes {
            let value = probs[base + class_index];
            if value > best {
                best = value;
                winner = class_index;
            }
        }
        labels.push(winner as u64);
    }
    labels
}

fn predict_values(
    trees: &[Tree],
    features: &[f64],
    rows: usize,
    columns: usize,
) -> Vec<f64> {
    validate_features(features, rows, columns).expect("invalid prediction features");
    let mut output = Vec::with_capacity(rows);
    let trees_f = trees.len() as f64;
    for row in 0..rows {
        let mut sum = 0.0;
        for tree in trees {
            let offset = leaf_for(tree, features, row, columns);
            sum += tree.values[offset];
        }
        output.push(sum / trees_f);
    }
    output
}

fn predict_values_parallel(
    trees: &[Tree],
    features: &[f64],
    rows: usize,
    columns: usize,
    threads: usize,
) -> Vec<f64> {
    if threads <= 1 || rows < 4096 {
        return predict_values(trees, features, rows, columns);
    }
    validate_features(features, rows, columns).expect("invalid prediction features");
    let workers = threads.min(rows.max(1));
    let chunk_size = (rows + workers - 1) / workers;
    let mut parts: Vec<Vec<f64>> = Vec::with_capacity(workers);
    thread::scope(|scope| {
        let mut handles = Vec::with_capacity(workers);
        for worker in 0..workers {
            let start = worker * chunk_size;
            let end = (start + chunk_size).min(rows);
            if start >= end {
                continue;
            }
            handles.push(scope.spawn(move || {
                let count = end - start;
                let mut local = Vec::with_capacity(count);
                let trees_f = trees.len() as f64;
                for local_row in 0..count {
                    let row = start + local_row;
                    let mut sum = 0.0;
                    for tree in trees {
                        let offset = leaf_for(tree, features, row, columns);
                        sum += tree.values[offset];
                    }
                    local.push(sum / trees_f);
                }
                local
            }));
        }
        for handle in handles {
            parts.push(handle.join().unwrap());
        }
    });
    let mut output = Vec::with_capacity(rows);
    for part in parts {
        output.extend(part);
    }
    output
}

fn read_f64s(path: &str) -> Result<Vec<f64>, String> {
    let mut file = File::open(path).map_err(|e| format!("open {path}: {e}"))?;
    let len = file
        .metadata()
        .map_err(|e| format!("metadata {path}: {e}"))?
        .len();
    if len % 8 != 0 {
        return Err("binary file length is not a multiple of 8".into());
    }
    let count = (len / 8) as usize;
    let mut out = Vec::with_capacity(count);
    let mut buf = [0u8; 64 * 1024];
    let mut remaining = count;
    while remaining > 0 {
        let take = remaining.min(buf.len() / 8);
        file.read_exact(&mut buf[..take * 8])
            .map_err(|e| format!("read {path}: {e}"))?;
        for i in 0..take {
            let bits = u64::from_le_bytes(buf[i * 8..i * 8 + 8].try_into().unwrap());
            out.push(f64::from_bits(bits));
        }
        remaining -= take;
    }
    Ok(out)
}

fn parse_tsv(path: &str) -> Result<Vec<Vec<f64>>, String> {
    let text = fs::read_to_string(path).map_err(|e| format!("read {path}: {e}"))?;
    let mut rows = Vec::new();
    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let mut row = Vec::new();
        for field in trimmed.split_whitespace() {
            let value: f64 = field.parse().map_err(|_| "bad number".to_string())?;
            if !value.is_finite() {
                return Err("non-finite number".into());
            }
            row.push(value);
        }
        rows.push(row);
    }
    if rows.is_empty() {
        return Err("empty table".into());
    }
    Ok(rows)
}

fn parse_u64(text: &str) -> Result<usize, String> {
    text.parse::<usize>().map_err(|_| "bad integer".into())
}

fn parse_f64(text: &str) -> Result<f64, String> {
    let value: f64 = text.parse::<f64>().map_err(|_| "bad float".to_string())?;
    if !value.is_finite() {
        return Err("non-finite float".into());
    }
    Ok(value)
}

fn parse_max_features(text: &str, columns: usize) -> Result<usize, String> {
    if text == "sqrt" {
        let count = (columns as f64).sqrt().floor() as usize;
        return Ok(count.max(1));
    }
    if text == "log2" {
        let count = (columns as f64).log2().floor() as usize;
        return Ok(count.max(1));
    }
    parse_u64(text)
}

fn write_text(path: &str, text: &str) -> Result<(), String> {
    let mut file = File::create(path).map_err(|e| format!("create {path}: {e}"))?;
    file.write_all(text.as_bytes())
        .map_err(|e| format!("write {path}: {e}"))
}

fn write_f64_array(path: &str, values: &[f64]) -> Result<(), String> {
    let mut out = String::with_capacity(values.len() * 8 + 2);
    out.push('[');
    for (index, value) in values.iter().enumerate() {
        if index > 0 {
            out.push(',');
        }
        out.push_str(&format!("{}", value));
    }
    out.push(']');
    write_text(path, &out)
}

fn write_u64_array(path: &str, values: &[u64]) -> Result<(), String> {
    let mut out = String::with_capacity(values.len() * 4 + 2);
    out.push('[');
    for (index, value) in values.iter().enumerate() {
        if index > 0 {
            out.push(',');
        }
        out.push_str(&value.to_string());
    }
    out.push(']');
    write_text(path, &out)
}

fn write_timing(
    prefix: &str,
    train_ns: u128,
    predict_ns: u128,
    train_rows: usize,
    test_rows: usize,
    features: usize,
    trees: usize,
) -> Result<(), String> {
    let text = format!(
        "{{\"train_ns\":{},\"predict_ns\":{},\"oob_ns\":0,\"train_rows\":{},\"test_rows\":{},\"features\":{},\"trees\":{}}}",
        train_ns, predict_ns, train_rows, test_rows, features, trees
    );
    write_text(&format!("{prefix}.timing.json"), &text)
}

struct RunArgs {
    task: String,
    train_path: String,
    test_path: String,
    prefix: String,
    trees: usize,
    max_features: usize,
    max_depth: usize,
    min_samples_leaf: usize,
    min_samples_split: usize,
    bootstrap: bool,
    sample_fraction: f64,
    seed: u64,
    classes: usize,
}

fn parse_common(args: &[String], binary: bool) -> Result<RunArgs, String> {
    if binary {
        if args.len() != 15 && args.len() != 16 {
            return Err("usage".into());
        }
        let task = args[0].clone();
        if task != "classification-bin" && task != "regression-bin" {
            return Err("unknown task".into());
        }
        Ok(RunArgs {
            task,
            train_path: args[1].clone(),
            test_path: args[3].clone(),
            prefix: args[4].clone(),
            trees: parse_u64(&args[5])?,
            max_features: parse_u64(&args[6])?,
            max_depth: parse_u64(&args[7])?,
            min_samples_leaf: parse_u64(&args[8])?,
            min_samples_split: parse_u64(&args[9])?,
            bootstrap: parse_u64(&args[10])? == 1,
            sample_fraction: parse_f64(&args[11])?,
            seed: parse_u64(&args[12])? as u64,
            classes: parse_u64(&args[13])?,
        })
    } else {
        if args.len() != 13 && args.len() != 14 {
            return Err("usage".into());
        }
        let task = args[0].clone();
        if task != "classification" && task != "regression" {
            return Err("unknown task".into());
        }
        Ok(RunArgs {
            task,
            train_path: args[1].clone(),
            test_path: args[2].clone(),
            prefix: args[3].clone(),
            trees: parse_u64(&args[4])?,
            max_features: parse_u64(&args[5])?,
            max_depth: parse_u64(&args[6])?,
            min_samples_leaf: parse_u64(&args[7])?,
            min_samples_split: parse_u64(&args[8])?,
            bootstrap: parse_u64(&args[9])? == 1,
            sample_fraction: parse_f64(&args[10])?,
            seed: parse_u64(&args[11])? as u64,
            classes: parse_u64(&args[12])?,
        })
    }
}

fn run_binary(args: &[String]) -> Result<(), String> {
    let parsed = parse_common(args, true)?;
    let threads = if args.len() == 16 {
        parse_u64(&args[15])?
    } else {
        1
    };
    if threads == 0 {
        return Err("zero threads".into());
    }
    let max_features = parse_max_features(&args[6], parse_u64(&args[14])?)?;
    let columns = parse_u64(&args[14])?;
    let train_x = read_f64s(&args[1])?;
    let train_rows = train_x.len() / columns;
    let train_y_raw = read_f64s(&args[2])?;
    if train_y_raw.len() != train_rows {
        return Err("target length mismatch".into());
    }
    let test_x = read_f64s(&args[3])?;
    let test_rows = test_x.len() / columns;
    let config = Config {
        trees: parsed.trees,
        max_features,
        max_depth: parsed.max_depth,
        min_samples_split: parsed.min_samples_split,
        min_samples_leaf: parsed.min_samples_leaf,
        bootstrap: parsed.bootstrap,
        sample_fraction: parsed.sample_fraction,
        seed: parsed.seed,
        threads,
    };

    if parsed.task == "classification-bin" {
        let mut labels = Vec::with_capacity(train_rows);
        for value in &train_y_raw {
            if *value < 0.0 || *value != value.floor() {
                return Err("non-integer label".into());
            }
            labels.push(*value as u64);
        }
        let fit_timer = Instant::now();
        let trees = fit_classifier(
            &train_x,
            &labels,
            train_rows,
            columns,
            parsed.classes,
            config,
        )?;
        let train_ns = fit_timer.elapsed().as_nanos();

        let predict_timer = Instant::now();
        let probabilities = predict_proba_parallel(
            &trees,
            &test_x,
            test_rows,
            columns,
            parsed.classes,
            threads,
        );
        let predict_ns = predict_timer.elapsed().as_nanos();
        let predicted_labels = predict_labels(&probabilities, test_rows, parsed.classes);
        write_f64_array(
            &format!("{}.probabilities.json", parsed.prefix),
            &probabilities,
        )?;
        write_u64_array(&format!("{}.labels.json", parsed.prefix), &predicted_labels)?;
        write_timing(
            &parsed.prefix,
            train_ns,
            predict_ns,
            train_rows,
            test_rows,
            columns,
            parsed.trees,
        )?;
    } else {
        let targets = train_y_raw;
        let fit_timer = Instant::now();
        let trees = fit_regressor(&train_x, &targets, train_rows, columns, config)?;
        let train_ns = fit_timer.elapsed().as_nanos();
        let predict_timer = Instant::now();
        let predictions = predict_values_parallel(&trees, &test_x, test_rows, columns, threads);
        let predict_ns = predict_timer.elapsed().as_nanos();
        write_f64_array(
            &format!("{}.predictions.json", parsed.prefix),
            &predictions,
        )?;
        write_timing(
            &parsed.prefix,
            train_ns,
            predict_ns,
            train_rows,
            test_rows,
            columns,
            parsed.trees,
        )?;
    }
    Ok(())
}

fn run_tsv(args: &[String]) -> Result<(), String> {
    let parsed = parse_common(args, false)?;
    let threads = if args.len() == 14 {
        parse_u64(&args[13])?
    } else {
        1
    };
    if threads == 0 {
        return Err("zero threads".into());
    }
    let train = parse_tsv(&args[1])?;
    let test = parse_tsv(&args[2])?;
    let columns = train[0].len() - 1;
    if test[0].len() != columns {
        return Err("test shape mismatch".into());
    }
    let max_features = parse_max_features(&args[5], columns)?;
    let train_rows = train.len();
    let test_rows = test.len();
    let mut train_x = Vec::with_capacity(train_rows * columns);
    for row in &train {
        train_x.extend_from_slice(&row[..columns]);
    }
    let mut test_x = Vec::with_capacity(test_rows * columns);
    for row in &test {
        test_x.extend_from_slice(&row[..]);
    }
    let config = Config {
        trees: parsed.trees,
        max_features,
        max_depth: parsed.max_depth,
        min_samples_split: parsed.min_samples_split,
        min_samples_leaf: parsed.min_samples_leaf,
        bootstrap: parsed.bootstrap,
        sample_fraction: parsed.sample_fraction,
        seed: parsed.seed,
        threads,
    };
    if parsed.task == "classification" {
        let mut labels = Vec::with_capacity(train_rows);
        for row in &train {
            let value = row[columns];
            if value < 0.0 || value != value.floor() {
                return Err("non-integer label".into());
            }
            labels.push(value as u64);
        }
        let fit_timer = Instant::now();
        let trees = fit_classifier(
            &train_x,
            &labels,
            train_rows,
            columns,
            parsed.classes,
            config,
        )?;
        let train_ns = fit_timer.elapsed().as_nanos();
        let predict_timer = Instant::now();
        let probabilities = predict_proba_parallel(
            &trees,
            &test_x,
            test_rows,
            columns,
            parsed.classes,
            threads,
        );
        let predict_ns = predict_timer.elapsed().as_nanos();
        let predicted_labels = predict_labels(&probabilities, test_rows, parsed.classes);
        write_f64_array(
            &format!("{}.probabilities.json", parsed.prefix),
            &probabilities,
        )?;
        write_u64_array(&format!("{}.labels.json", parsed.prefix), &predicted_labels)?;
        write_timing(
            &parsed.prefix,
            train_ns,
            predict_ns,
            train_rows,
            test_rows,
            columns,
            parsed.trees,
        )?;
    } else {
        let mut targets = Vec::with_capacity(train_rows);
        for row in &train {
            targets.push(row[columns]);
        }
        let fit_timer = Instant::now();
        let trees = fit_regressor(&train_x, &targets, train_rows, columns, config)?;
        let train_ns = fit_timer.elapsed().as_nanos();
        let predict_timer = Instant::now();
        let predictions = predict_values_parallel(&trees, &test_x, test_rows, columns, threads);
        let predict_ns = predict_timer.elapsed().as_nanos();
        write_f64_array(
            &format!("{}.predictions.json", parsed.prefix),
            &predictions,
        )?;
        write_timing(
            &parsed.prefix,
            train_ns,
            predict_ns,
            train_rows,
            test_rows,
            columns,
            parsed.trees,
        )?;
    }
    Ok(())
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    let result = if args.first().map(|s| s.as_str()) == Some("classification-bin")
        || args.first().map(|s| s.as_str()) == Some("regression-bin")
    {
        run_binary(&args)
    } else {
        run_tsv(&args)
    };
    if let Err(error) = result {
        eprintln!("rf_runner_rust: {error}");
        process::exit(1);
    }
}

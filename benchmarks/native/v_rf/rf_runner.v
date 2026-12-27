module main

import math
import math.bits
import os
import strconv
import strings
import time

const splitmix_gamma = u64(11400714819323198485)

struct Config {
	trees              int
	max_features       int
	max_depth          int
	min_samples_split  int
	min_samples_leaf   int
	bootstrap          bool
	sample_fraction    f64
	seed               u64
	threads            int
}

struct Rng {
mut:
	state u64
}

fn new_rng(seed u64) Rng {
	return Rng{
		state: seed
	}
}

@[inline]
fn splitmix_mix(z u64) u64 {
	z1 := (z ^ (z >> 30)) * u64(13787848793156543929)
	z2 := (z1 ^ (z1 >> 27)) * u64(10723151780598845931)
	return z2 ^ (z2 >> 31)
}

@[inline]
fn (mut r Rng) next() u64 {
	r.state = r.state + splitmix_gamma
	return splitmix_mix(r.state)
}

@[inline]
fn (mut r Rng) below(n u64) u64 {
	skip := (u64(0xFFFFFFFFFFFFFFFF) - n + 1) % n
	for {
		x := r.next()
		if x >= skip {
			return x % n
		}
	}
	return 0
}

fn (mut r Rng) shuffle(mut xs []int) {
	mut i := xs.len
	for i > 1 {
		j := int(r.below(u64(i)))
		i--
		if j != i {
			tmp := xs[i]
			xs[i] = xs[j]
			xs[j] = tmp
		}
	}
}

@[inline]
fn f64_sort_key(value f64) u64 {
	b := bits.f64_bits(value)
	mag := b & u64(0x7FFFFFFFFFFFFFFF)
	if mag == 0 {
		return u64(0x8000000000000000)
	}
	if (b >> 63) != 0 {
		return ~b
	}
	return b ^ u64(0x8000000000000000)
}

struct Observation {
	key   u64
	value f64
	row   int
}

const leaf_feature = u32(0xFFFFFFFF)

struct Node {
	threshold    f64
	feature      u32
	left         u32
	right        u32
	value_offset u32
}

struct Tree {
mut:
	nodes  []Node
	values []f64
}

struct Scratch {
mut:
	observations     []Observation
	observations_tmp []Observation
	radix_counts     []int
	feature_order    []int
	left_counts      []int
	totals           []int
}

struct TreeResult {
	index int
	tree  Tree
}

struct VecResult {
	index  int
	values []f64
}

fn new_scratch(max_samples int, columns int, n_classes int) Scratch {
	return Scratch{
		observations: []Observation{cap: max_samples}
		observations_tmp: []Observation{len: max_samples}
		radix_counts: []int{len: 2048, init: 0}
		feature_order: []int{cap: columns}
		left_counts: []int{len: n_classes, init: 0}
		totals: []int{len: n_classes, init: 0}
	}
}

@[inline]
fn threshold_between(low f64, high f64) f64 {
	return low * 0.5 + high * 0.5
}

@[inline]
fn leaf_node(value_offset int) Node {
	return Node{
		threshold: 0.0
		feature: leaf_feature
		left: 0
		right: 0
		value_offset: u32(value_offset)
	}
}

@[inline]
fn internal_node(feature int, threshold f64, left int, right int) Node {
	return Node{
		threshold: threshold
		feature: u32(feature)
		left: u32(left)
		right: u32(right)
		value_offset: 0
	}
}

fn bootstrap_sample_count(rows int, config Config) int {
	if !config.bootstrap {
		return rows
	}
	scaled := int(math.floor(f64(rows) * config.sample_fraction))
	if scaled < 1 {
		return 1
	}
	if scaled > rows {
		return rows
	}
	return scaled
}

fn draw_bag(rows int, config Config, mut rng Rng) []int {
	mut indices := []int{cap: bootstrap_sample_count(rows, config)}
	if config.bootstrap {
		sample_count := bootstrap_sample_count(rows, config)
		for _ in 0 .. sample_count {
			indices << int(rng.below(u64(rows)))
		}
	} else {
		for row in 0 .. rows {
			indices << row
		}
	}
	return indices
}

const radix_size = 2048
const radix_mask = u64(2047)
const radix_threshold = 4096

fn cmp_observation(a &Observation, b &Observation) int {
	if a.key < b.key {
		return -1
	}
	if a.key > b.key {
		return 1
	}
	if a.row < b.row {
		return -1
	}
	if a.row > b.row {
		return 1
	}
	return 0
}

fn radix_pass(src []Observation, mut dst []Observation, mut counts []int, shift u64, n int) {
	unsafe {
		src_ptr := &src[0]
		mut dst_ptr := &dst[0]
		mut counts_ptr := &counts[0]
		for i in 0 .. radix_size {
			counts_ptr[i] = 0
		}
		for index in 0 .. n {
			bucket := int((src_ptr[index].key >> shift) & radix_mask)
			counts_ptr[bucket]++
		}
		mut total := 0
		for i in 0 .. radix_size {
			value := counts_ptr[i]
			counts_ptr[i] = total
			total += value
		}
		for index in 0 .. n {
			item := src_ptr[index]
			bucket := int((item.key >> shift) & radix_mask)
			position := counts_ptr[bucket]
			dst_ptr[position] = item
			counts_ptr[bucket] = position + 1
		}
	}
}

fn radix_sort_observations(mut xs []Observation, mut tmp []Observation, mut counts []int) {
	n := xs.len
	if n < radix_threshold {
		xs.sort_with_compare(cmp_observation)
		return
	}
	radix_pass(xs, mut tmp, mut counts, u64(0), n)
	radix_pass(tmp, mut xs, mut counts, u64(11), n)
	radix_pass(xs, mut tmp, mut counts, u64(22), n)
	radix_pass(tmp, mut xs, mut counts, u64(33), n)
	radix_pass(xs, mut tmp, mut counts, u64(44), n)
	radix_pass(tmp, mut xs, mut counts, u64(55), n)
}

fn fill_observations(mut scratch Scratch, features []f64, feature int, columns int, indices []int, start int, end int) {
	n := end - start
	unsafe {
		scratch.observations.len = n
		mut obs_ptr := &scratch.observations[0]
		indices_ptr := &indices[0]
		features_ptr := &features[0]
		for index in 0 .. n {
			row := indices_ptr[start + index]
			value := features_ptr[row * columns + feature]
			obs_ptr[index] = Observation{
				key: f64_sort_key(value)
				value: value
				row: row
			}
		}
	}
	radix_sort_observations(mut scratch.observations, mut scratch.observations_tmp, mut scratch.radix_counts)
}

fn add_class_leaf(mut tree Tree, totals []int, total int) int {
	offset := tree.values.len
	total_f := f64(total)
	for count in totals {
		tree.values << f64(count) / total_f
	}
	tree.nodes << leaf_node(offset)
	return tree.nodes.len - 1
}

fn build_classifier_node(
	features []f64,
	labels []int,
	columns int,
	n_classes int,
	mut indices []int,
	start int,
	end int,
	depth int,
	config Config,
	mut rng Rng,
	mut tree Tree,
	mut scratch Scratch,
) int {
	samples := end - start
	for class_index in 0 .. n_classes {
		scratch.totals[class_index] = 0
	}
	for index in start .. end {
		row := indices[index]
		label := labels[row]
		scratch.totals[label]++
	}

	min_leaf := config.min_samples_leaf
	depth_reached := config.max_depth > 0 && depth >= config.max_depth
	too_small := samples < config.min_samples_split || samples < min_leaf * 2
	pure := scratch.totals[labels[indices[start]]] == samples
	if pure || depth_reached || too_small {
		return add_class_leaf(mut tree, scratch.totals, samples)
	}

	scratch.feature_order.clear()
	for feature in 0 .. columns {
		scratch.feature_order << feature
	}
	rng.shuffle(mut scratch.feature_order)
	mut candidates := columns
	if config.max_features != 0 && config.max_features < columns {
		candidates = config.max_features
	}

	samples_f := f64(samples)
	mut parent_score := 0.0
	for class_index in 0 .. n_classes {
		value := f64(scratch.totals[class_index])
		parent_score += value * value / samples_f
	}
	mut best_score := parent_score
	mut best_feature := 0
	mut best_threshold := 0.0
	mut found := false

	for candidate in 0 .. candidates {
		feature := scratch.feature_order[candidate]
		fill_observations(mut scratch, features, feature, columns, indices, start, end)
		for class_index in 0 .. n_classes {
			scratch.left_counts[class_index] = 0
		}
		mut left_sq := 0.0
		mut right_sq := 0.0
		for class_index in 0 .. n_classes {
			total := f64(scratch.totals[class_index])
			right_sq += total * total
		}
		unsafe {
			obs_ptr := &scratch.observations[0]
			labels_ptr := &labels[0]
			mut counts_ptr := &scratch.left_counts[0]
			totals_ptr := &scratch.totals[0]
			for position in 0 .. (samples - 1) {
				row := obs_ptr[position].row
				value := obs_ptr[position].value
				label := labels_ptr[row]
				before := counts_ptr[label]
				after := before + 1
				counts_ptr[label] = after
				before_f := f64(before)
				after_f := f64(after)
				left_sq += after_f * after_f - before_f * before_f
				right_before := f64(totals_ptr[label] - before)
				right_after := f64(totals_ptr[label] - after)
				right_sq += right_after * right_after - right_before * right_before
				next_value := obs_ptr[position + 1].value
				if value == next_value {
					continue
				}
				left := position + 1
				right := samples - left
				if left < min_leaf || right < min_leaf {
					continue
				}
				left_f := f64(left)
				right_f := f64(right)
				score := left_sq / left_f + right_sq / right_f
				if score > best_score {
					best_score = score
					best_feature = feature
					best_threshold = threshold_between(value, next_value)
					found = true
				}
			}
		}
	}

	if !found {
		return add_class_leaf(mut tree, scratch.totals, samples)
	}

	mut left_pos := start
	unsafe {
		mut indices_ptr := &indices[0]
		features_ptr := &features[0]
		for index in start .. end {
			row := indices_ptr[index]
			value := features_ptr[row * columns + best_feature]
			if value <= best_threshold {
				if left_pos != index {
					tmp := indices_ptr[left_pos]
					indices_ptr[left_pos] = indices_ptr[index]
					indices_ptr[index] = tmp
				}
				left_pos++
			}
		}
	}

	node_id := tree.nodes.len
	tree.nodes << leaf_node(0)
	left_id := build_classifier_node(features, labels, columns, n_classes, mut indices, start, left_pos, depth + 1, config, mut rng, mut tree, mut scratch)
	right_id := build_classifier_node(features, labels, columns, n_classes, mut indices, left_pos, end, depth + 1, config, mut rng, mut tree, mut scratch)
	tree.nodes[node_id] = internal_node(best_feature, best_threshold, left_id, right_id)
	return node_id
}

fn fit_classifier_tree(features []f64, labels []int, columns int, n_classes int, rows int, config Config, seed u64) Tree {
	mut rng := new_rng(seed)
	mut indices := draw_bag(rows, config, mut rng)
	mut tree := Tree{
		nodes: []Node{}
		values: []f64{}
	}
	mut scratch := new_scratch(bootstrap_sample_count(rows, config), columns, n_classes)
	build_classifier_node(features, labels, columns, n_classes, mut indices, 0, indices.len, 0, config, mut rng, mut tree, mut scratch)
	return tree
}

fn prepare_regression_node(targets []f64, indices []int) (f64, f64, f64) {
	samples_f := f64(indices.len)
	mut sum := 0.0
	mut mean := 0.0
	mut centered_sum := 0.0
	mut centered_sq := 0.0
	unsafe {
		indices_ptr := &indices[0]
		targets_ptr := &targets[0]
		for index in 0 .. indices.len {
			sum += targets_ptr[indices_ptr[index]]
		}
		mean = sum / samples_f
		for index in 0 .. indices.len {
			delta := targets_ptr[indices_ptr[index]] - mean
			centered_sum += delta
			centered_sq += delta * delta
		}
	}
	return mean, centered_sum, centered_sq
}

fn add_regression_leaf(mut tree Tree, value f64) int {
	offset := tree.values.len
	tree.values << value
	tree.nodes << leaf_node(offset)
	return tree.nodes.len - 1
}

fn build_regressor_node(
	features []f64,
	targets []f64,
	columns int,
	indices []int,
	sorted_indices []int,
	depth int,
	config Config,
	mut rng Rng,
	mut tree Tree,
	mut scratch Scratch,
) int {
	samples := indices.len
	mean, centered_sum, centered_sq := prepare_regression_node(targets, indices)
	min_leaf := config.min_samples_leaf
	depth_reached := config.max_depth > 0 && depth >= config.max_depth
	too_small := samples < config.min_samples_split || samples < min_leaf * 2
	if centered_sq <= 0.0 || depth_reached || too_small {
		return add_regression_leaf(mut tree, mean)
	}

	scratch.feature_order.clear()
	for feature in 0 .. columns {
		scratch.feature_order << feature
	}
	rng.shuffle(mut scratch.feature_order)
	mut candidates := columns
	if config.max_features != 0 && config.max_features < columns {
		candidates = config.max_features
	}

	mut best_error := centered_sq
	mut best_feature := 0
	mut best_threshold := 0.0
	mut found := false

	for candidate in 0 .. candidates {
		feature := scratch.feature_order[candidate]
		fill_observations(mut scratch, features, feature, columns, sorted_indices, 0, sorted_indices.len)
		mut left_sum := 0.0
		mut left_sq := 0.0
		unsafe {
			obs_ptr := &scratch.observations[0]
			targets_ptr := &targets[0]
			for position in 0 .. (samples - 1) {
				row := obs_ptr[position].row
				value := obs_ptr[position].value
				delta := targets_ptr[row] - mean
				left_sum += delta
				left_sq += delta * delta
				next_value := obs_ptr[position + 1].value
				if value == next_value {
					continue
				}
				left := position + 1
				right := samples - left
				if left < min_leaf || right < min_leaf {
					continue
				}
				left_f := f64(left)
				right_f := f64(right)
				right_sum := centered_sum - left_sum
				right_sq := centered_sq - left_sq
				error := left_sq - left_sum * left_sum / left_f + right_sq - right_sum * right_sum / right_f
				if error < best_error {
					best_error = error
					best_feature = feature
					best_threshold = threshold_between(value, next_value)
					found = true
				}
			}
		}
	}

	if !found {
		return add_regression_leaf(mut tree, mean)
	}

	mut left_indices := []int{cap: samples}
	mut right_indices := []int{cap: samples}
	for row in indices {
		value := features[row * columns + best_feature]
		if value <= best_threshold {
			left_indices << row
		} else {
			right_indices << row
		}
	}
	mut left_sorted := []int{cap: samples}
	mut right_sorted := []int{cap: samples}
	for row in sorted_indices {
		value := features[row * columns + best_feature]
		if value <= best_threshold {
			left_sorted << row
		} else {
			right_sorted << row
		}
	}

	node_id := tree.nodes.len
	tree.nodes << leaf_node(0)
	left_id := build_regressor_node(features, targets, columns, left_indices, left_sorted, depth + 1, config, mut rng, mut tree, mut scratch)
	right_id := build_regressor_node(features, targets, columns, right_indices, right_sorted, depth + 1, config, mut rng, mut tree, mut scratch)
	tree.nodes[node_id] = internal_node(best_feature, best_threshold, left_id, right_id)
	return node_id
}

fn fit_regressor_tree(features []f64, targets []f64, columns int, rows int, config Config, seed u64) Tree {
	mut rng := new_rng(seed)
	indices := draw_bag(rows, config, mut rng)
	mut sorted_indices := indices.clone()
	sorted_indices.sort()
	mut tree := Tree{
		nodes: []Node{}
		values: []f64{}
	}
	mut scratch := new_scratch(bootstrap_sample_count(rows, config), columns, 0)
	build_regressor_node(features, targets, columns, indices, sorted_indices, 0, config, mut rng, mut tree, mut scratch)
	return tree
}

fn fit_classifier_worker(
	features []f64,
	labels []int,
	columns int,
	n_classes int,
	rows int,
	config Config,
	worker int,
	threads int,
	ch chan TreeResult,
) {
	mut tree_index := worker
	for tree_index < config.trees {
		tree := fit_classifier_tree(features, labels, columns, n_classes, rows, config, config.seed + u64(tree_index))
		ch <- TreeResult{
			index: tree_index
			tree: tree
		}
		tree_index += threads
	}
}

fn fit_regressor_worker(
	features []f64,
	targets []f64,
	columns int,
	rows int,
	config Config,
	worker int,
	threads int,
	ch chan TreeResult,
) {
	mut tree_index := worker
	for tree_index < config.trees {
		tree := fit_regressor_tree(features, targets, columns, rows, config, config.seed + u64(tree_index))
		ch <- TreeResult{
			index: tree_index
			tree: tree
		}
		tree_index += threads
	}
}

fn validate_features(features []f64, rows int, columns int) {
	if rows == 0 || columns == 0 || features.len != rows * columns {
		panic('invalid feature shape')
	}
	for value in features {
		if !math.is_finite(value) {
			panic('non-finite feature')
		}
	}
}

fn fit_classifier(features []f64, labels []int, rows int, columns int, n_classes int, config Config) []Tree {
	validate_features(features, rows, columns)
	if config.threads <= 1 {
		mut rng := new_rng(config.seed)
		mut scratch := new_scratch(bootstrap_sample_count(rows, config), columns, n_classes)
		mut trees := []Tree{cap: config.trees}
		for _ in 0 .. config.trees {
			mut indices := draw_bag(rows, config, mut rng)
			mut tree := Tree{
				nodes: []Node{}
				values: []f64{}
			}
			build_classifier_node(features, labels, columns, n_classes, mut indices, 0, indices.len, 0, config, mut rng, mut tree, mut scratch)
			trees << tree
		}
		return trees
	}

	mut workers := config.threads
	if workers > config.trees {
		workers = config.trees
	}
	mut ch := chan TreeResult{cap: config.trees}
	for worker in 0 .. workers {
		spawn fit_classifier_worker(features, labels, columns, n_classes, rows, config, worker, workers, ch)
	}
	mut trees := []Tree{len: config.trees}
	for _ in 0 .. config.trees {
		result := <-ch
		trees[result.index] = result.tree
	}
	return trees
}

fn fit_regressor(features []f64, targets []f64, rows int, columns int, config Config) []Tree {
	validate_features(features, rows, columns)
	if config.threads <= 1 {
		mut rng := new_rng(config.seed)
		mut scratch := new_scratch(bootstrap_sample_count(rows, config), columns, 0)
		mut trees := []Tree{cap: config.trees}
		for _ in 0 .. config.trees {
			indices := draw_bag(rows, config, mut rng)
			mut sorted_indices := indices.clone()
			sorted_indices.sort()
			mut tree := Tree{
				nodes: []Node{}
				values: []f64{}
			}
			build_regressor_node(features, targets, columns, indices, sorted_indices, 0, config, mut rng, mut tree, mut scratch)
			trees << tree
		}
		return trees
	}

	mut workers := config.threads
	if workers > config.trees {
		workers = config.trees
	}
	mut ch := chan TreeResult{cap: config.trees}
	for worker in 0 .. workers {
		spawn fit_regressor_worker(features, targets, columns, rows, config, worker, workers, ch)
	}
	mut trees := []Tree{len: config.trees}
	for _ in 0 .. config.trees {
		result := <-ch
		trees[result.index] = result.tree
	}
	return trees
}

@[inline]
fn leaf_for(tree Tree, features []f64, row int, columns int) int {
	base := row * columns
	mut node_id := 0
	for {
		node := tree.nodes[node_id]
		if node.feature == leaf_feature {
			return int(node.value_offset)
		}
		if features[base + int(node.feature)] <= node.threshold {
			node_id = int(node.left)
		} else {
			node_id = int(node.right)
		}
	}
	return 0
}

fn predict_proba(trees []Tree, features []f64, rows int, columns int, n_classes int) []f64 {
	validate_features(features, rows, columns)
	mut output := []f64{len: rows * n_classes, init: 0.0}
	trees_f := f64(trees.len)
	for row in 0 .. rows {
		base := row * n_classes
		for tree in trees {
			offset := leaf_for(tree, features, row, columns)
			for class_index in 0 .. n_classes {
				output[base + class_index] += tree.values[offset + class_index]
			}
		}
		for class_index in 0 .. n_classes {
			output[base + class_index] /= trees_f
		}
	}
	return output
}

fn predict_proba_worker(
	trees []Tree,
	features []f64,
	rows int,
	columns int,
	n_classes int,
	worker int,
	workers int,
	ch chan VecResult,
) {
	chunk := (rows + workers - 1) / workers
	start := worker * chunk
	if start >= rows {
		ch <- VecResult{
			index: worker
			values: []f64{}
		}
		return
	}
	mut end := start + chunk
	if end > rows {
		end = rows
	}
	count := end - start
	mut local := []f64{len: count * n_classes, init: 0.0}
	trees_f := f64(trees.len)
	for local_row in 0 .. count {
		row := start + local_row
		base := local_row * n_classes
		for tree in trees {
			offset := leaf_for(tree, features, row, columns)
			for class_index in 0 .. n_classes {
				local[base + class_index] += tree.values[offset + class_index]
			}
		}
		for class_index in 0 .. n_classes {
			local[base + class_index] /= trees_f
		}
	}
	ch <- VecResult{
		index: worker
		values: local
	}
}

fn predict_proba_parallel(trees []Tree, features []f64, rows int, columns int, n_classes int, threads int) []f64 {
	if threads <= 1 || rows < 4096 {
		return predict_proba(trees, features, rows, columns, n_classes)
	}
	validate_features(features, rows, columns)
	mut workers := threads
	if workers > rows {
		workers = rows
	}
	mut ch := chan VecResult{cap: workers}
	for worker in 0 .. workers {
		spawn predict_proba_worker(trees, features, rows, columns, n_classes, worker, workers, ch)
	}
	mut parts := []VecResult{cap: workers}
	for _ in 0 .. workers {
		parts << <-ch
	}
	parts.sort_with_compare(fn (a &VecResult, b &VecResult) int {
		if a.index < b.index {
			return -1
		}
		if a.index > b.index {
			return 1
		}
		return 0
	})
	mut output := []f64{cap: rows * n_classes}
	for part in parts {
		for value in part.values {
			output << value
		}
	}
	return output
}

fn predict_labels(probs []f64, rows int, n_classes int) []int {
	mut labels := []int{cap: rows}
	for row in 0 .. rows {
		base := row * n_classes
		mut winner := 0
		mut best := probs[base]
		for class_index in 1 .. n_classes {
			value := probs[base + class_index]
			if value > best {
				best = value
				winner = class_index
			}
		}
		labels << winner
	}
	return labels
}

fn predict_values(trees []Tree, features []f64, rows int, columns int) []f64 {
	validate_features(features, rows, columns)
	mut output := []f64{cap: rows}
	trees_f := f64(trees.len)
	for row in 0 .. rows {
		mut sum := 0.0
		for tree in trees {
			offset := leaf_for(tree, features, row, columns)
			sum += tree.values[offset]
		}
		output << sum / trees_f
	}
	return output
}

fn predict_values_worker(trees []Tree, features []f64, rows int, columns int, worker int, workers int, ch chan VecResult) {
	chunk := (rows + workers - 1) / workers
	start := worker * chunk
	if start >= rows {
		ch <- VecResult{
			index: worker
			values: []f64{}
		}
		return
	}
	mut end := start + chunk
	if end > rows {
		end = rows
	}
	count := end - start
	mut local := []f64{cap: count}
	trees_f := f64(trees.len)
	for local_row in 0 .. count {
		row := start + local_row
		mut sum := 0.0
		for tree in trees {
			offset := leaf_for(tree, features, row, columns)
			sum += tree.values[offset]
		}
		local << sum / trees_f
	}
	ch <- VecResult{
		index: worker
		values: local
	}
}

fn predict_values_parallel(trees []Tree, features []f64, rows int, columns int, threads int) []f64 {
	if threads <= 1 || rows < 4096 {
		return predict_values(trees, features, rows, columns)
	}
	validate_features(features, rows, columns)
	mut workers := threads
	if workers > rows {
		workers = rows
	}
	mut ch := chan VecResult{cap: workers}
	for worker in 0 .. workers {
		spawn predict_values_worker(trees, features, rows, columns, worker, workers, ch)
	}
	mut parts := []VecResult{cap: workers}
	for _ in 0 .. workers {
		parts << <-ch
	}
	parts.sort_with_compare(fn (a &VecResult, b &VecResult) int {
		if a.index < b.index {
			return -1
		}
		if a.index > b.index {
			return 1
		}
		return 0
	})
	mut output := []f64{cap: rows}
	for part in parts {
		for value in part.values {
			output << value
		}
	}
	return output
}

fn read_f64s(path string) []f64 {
	byte_len := os.file_size(path)
	if byte_len % 8 != 0 {
		panic('binary file length is not a multiple of 8')
	}
	count := int(byte_len / 8)
	mut out := []f64{cap: count}
	mut file := os.open(path) or { panic(err) }
	defer {
		file.close()
	}
	mut offset := u64(0)
	chunk_values := 8192
	for offset < byte_len {
		mut take := chunk_values
		remaining := int((byte_len - offset) / 8)
		if remaining < take {
			take = remaining
		}
		bytes := file.read_bytes_at(take * 8, offset)
		for i in 0 .. take {
			base := i * 8
			mut raw := u64(bytes[base]) | (u64(bytes[base + 1]) << 8) | (u64(bytes[base + 2]) << 16) | (u64(bytes[base + 3]) << 24) | (u64(bytes[base + 4]) << 32) | (u64(bytes[base + 5]) << 40) | (u64(bytes[base + 6]) << 48) | (u64(bytes[base + 7]) << 56)
			out << bits.f64_from_bits(raw)
		}
		offset += u64(take * 8)
	}
	return out
}

fn parse_tsv(path string) [][]f64 {
	text := os.read_file(path) or { panic(err) }
	mut rows := [][]f64{}
	for line in text.split('\n') {
		trimmed := line.trim_space()
		if trimmed == '' {
			continue
		}
		mut row := []f64{}
		for field in trimmed.split('\t') {
			value := strconv.atof64(field, strconv.AtoF64Param{}) or { panic(err) }
			if !math.is_finite(value) {
				panic('non-finite number')
			}
			row << value
		}
		rows << row
	}
	if rows.len == 0 {
		panic('empty table')
	}
	return rows
}

fn parse_u64(text string) int {
	return int(strconv.parse_uint(text, 10, 64) or { panic(err) })
}

fn parse_f64(text string) f64 {
	value := strconv.atof64(text, strconv.AtoF64Param{}) or { panic(err) }
	if !math.is_finite(value) {
		panic('non-finite float')
	}
	return value
}

fn parse_max_features(text string, columns int) int {
	if text == 'sqrt' {
		count := int(math.floor(math.sqrt(f64(columns))))
		if count < 1 {
			return 1
		}
		return count
	}
	if text == 'log2' {
		count := int(math.floor(math.log2(f64(columns))))
		if count < 1 {
			return 1
		}
		return count
	}
	return parse_u64(text)
}

fn write_text(path string, text string) {
	os.write_file(path, text) or { panic(err) }
}

fn write_f64_array(path string, values []f64) {
	mut sb := strings.new_builder(values.len * 12 + 2)
	sb.write_string('[')
	for index, value in values {
		if index > 0 {
			sb.write_string(',')
		}
		sb.write_string(strconv.f64_to_str_l(value))
	}
	sb.write_string(']')
	write_text(path, sb.str())
}

fn write_int_array(path string, values []int) {
	mut sb := strings.new_builder(values.len * 4 + 2)
	sb.write_string('[')
	for index, value in values {
		if index > 0 {
			sb.write_string(',')
		}
		sb.write_string('${value}')
	}
	sb.write_string(']')
	write_text(path, sb.str())
}

fn write_timing(prefix string, train_ns u64, predict_ns u64, train_rows int, test_rows int, features int, trees int) {
	text := '{"train_ns":${train_ns},"predict_ns":${predict_ns},"oob_ns":0,"train_rows":${train_rows},"test_rows":${test_rows},"features":${features},"trees":${trees}}'
	write_text('${prefix}.timing.json', text)
}

fn run_binary(args []string) {
	task := args[0]
	columns := parse_u64(args[14])
	mut threads := 1
	if args.len == 16 {
		threads = parse_u64(args[15])
	}
	max_features := parse_max_features(args[6], columns)
	train_x := read_f64s(args[1])
	train_rows := train_x.len / columns
	train_y_raw := read_f64s(args[2])
	if train_y_raw.len != train_rows {
		panic('target length mismatch')
	}
	test_x := read_f64s(args[3])
	test_rows := test_x.len / columns
	config := Config{
		trees: parse_u64(args[5])
		max_features: max_features
		max_depth: parse_u64(args[7])
		min_samples_leaf: parse_u64(args[8])
		min_samples_split: parse_u64(args[9])
		bootstrap: parse_u64(args[10]) == 1
		sample_fraction: parse_f64(args[11])
		seed: u64(parse_u64(args[12]))
		threads: threads
	}
	prefix := args[4]
	mut started := time.StopWatch{}
	started.start()
	if task == 'classification-bin' {
		n_classes := parse_u64(args[13])
		mut labels := []int{cap: train_rows}
		for value in train_y_raw {
			if value < 0.0 || value != math.floor(value) {
				panic('non-integer label')
			}
			labels << int(value)
		}
		trees := fit_classifier(train_x, labels, train_rows, columns, n_classes, config)
		train_ns := u64(started.elapsed().nanoseconds())
		started.restart()
		probabilities := predict_proba_parallel(trees, test_x, test_rows, columns, n_classes, threads)
		predict_ns := u64(started.elapsed().nanoseconds())
		predicted_labels := predict_labels(probabilities, test_rows, n_classes)
		write_f64_array('${prefix}.probabilities.json', probabilities)
		write_int_array('${prefix}.labels.json', predicted_labels)
		write_timing(prefix, train_ns, predict_ns, train_rows, test_rows, columns, config.trees)
	} else {
		trees := fit_regressor(train_x, train_y_raw, train_rows, columns, config)
		train_ns := u64(started.elapsed().nanoseconds())
		started.restart()
		predictions := predict_values_parallel(trees, test_x, test_rows, columns, threads)
		predict_ns := u64(started.elapsed().nanoseconds())
		write_f64_array('${prefix}.predictions.json', predictions)
		write_timing(prefix, train_ns, predict_ns, train_rows, test_rows, columns, config.trees)
	}
}

fn run_tsv(args []string) {
	task := args[0]
	train := parse_tsv(args[1])
	test := parse_tsv(args[2])
	columns := train[0].len - 1
	if test[0].len != columns {
		panic('test shape mismatch')
	}
	mut threads := 1
	if args.len == 14 {
		threads = parse_u64(args[13])
	}
	max_features := parse_max_features(args[5], columns)
	train_rows := train.len
	test_rows := test.len
	mut train_x := []f64{cap: train_rows * columns}
	for row in train {
		for column in 0 .. columns {
			train_x << row[column]
		}
	}
	mut test_x := []f64{cap: test_rows * columns}
	for row in test {
		for column in 0 .. columns {
			test_x << row[column]
		}
	}
	config := Config{
		trees: parse_u64(args[4])
		max_features: max_features
		max_depth: parse_u64(args[6])
		min_samples_leaf: parse_u64(args[7])
		min_samples_split: parse_u64(args[8])
		bootstrap: parse_u64(args[9]) == 1
		sample_fraction: parse_f64(args[10])
		seed: u64(parse_u64(args[11]))
		threads: threads
	}
	prefix := args[3]
	mut started := time.StopWatch{}
	started.start()
	if task == 'classification' {
		n_classes := parse_u64(args[12])
		mut labels := []int{cap: train_rows}
		for row in train {
			value := row[columns]
			if value < 0.0 || value != math.floor(value) {
				panic('non-integer label')
			}
			labels << int(value)
		}
		trees := fit_classifier(train_x, labels, train_rows, columns, n_classes, config)
		train_ns := u64(started.elapsed().nanoseconds())
		started.restart()
		probabilities := predict_proba_parallel(trees, test_x, test_rows, columns, n_classes, threads)
		predict_ns := u64(started.elapsed().nanoseconds())
		predicted_labels := predict_labels(probabilities, test_rows, n_classes)
		write_f64_array('${prefix}.probabilities.json', probabilities)
		write_int_array('${prefix}.labels.json', predicted_labels)
		write_timing(prefix, train_ns, predict_ns, train_rows, test_rows, columns, config.trees)
	} else {
		mut targets := []f64{cap: train_rows}
		for row in train {
			targets << row[columns]
		}
		trees := fit_regressor(train_x, targets, train_rows, columns, config)
		train_ns := u64(started.elapsed().nanoseconds())
		started.restart()
		predictions := predict_values_parallel(trees, test_x, test_rows, columns, threads)
		predict_ns := u64(started.elapsed().nanoseconds())
		write_f64_array('${prefix}.predictions.json', predictions)
		write_timing(prefix, train_ns, predict_ns, train_rows, test_rows, columns, config.trees)
	}
}

fn main() {
	args := os.args[1..]
	if args.len == 0 {
		panic('usage')
	}
	if args[0] == 'classification-bin' || args[0] == 'regression-bin' {
		run_binary(args)
	} else {
		run_tsv(args)
	}
}

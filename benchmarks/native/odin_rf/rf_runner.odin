package main

import "core:fmt"
import "core:math"
import "core:os"
import "core:slice"
import "core:strconv"
import "core:strings"
import "core:thread"
import "core:time"

SPLITMIX_GAMMA :: u64(11400714819323198485)

Config :: struct {
	trees:             int,
	max_features:      int,
	max_depth:         int,
	min_samples_split: int,
	min_samples_leaf:  int,
	bootstrap:         bool,
	sample_fraction:   f64,
	seed:              u64,
	threads:           int,
}

Rng :: struct {
	state: u64,
}

Observation :: struct {
	key:   u64,
	value: f64,
	row:   int,
}

LEAF_FEATURE :: u32(0xFFFFFFFF)

Node :: struct {
	threshold:    f64,
	feature:      u32,
	left:         u32,
	right:        u32,
	value_offset: u32,
}

Tree :: struct {
	nodes:  [dynamic]Node,
	values: [dynamic]f64,
}

Scratch :: struct {
	observations:     [dynamic]Observation,
	observations_tmp: []Observation,
	radix_counts:     []int,
	feature_order:    [dynamic]int,
	left_counts:      []int,
	totals:           []int,
}

Tree_Worker_Data :: struct {
	features:  []f64,
	labels:    []u64,
	targets:   []f64,
	columns:   int,
	n_classes: int,
	rows:      int,
	config:    Config,
	trees:     []Tree,
	worker:    int,
	workers:   int,
	is_reg:    bool,
}

Vec_Worker_Data :: struct {
	trees:     []Tree,
	features:  []f64,
	output:    []f64,
	rows:      int,
	columns:   int,
	n_classes: int,
	worker:    int,
	workers:   int,
	is_reg:    bool,
}

fail :: proc(message: string) -> ! {
	fmt.eprintln("rf_runner_odin:", message)
	os.exit(1)
}

validate_features :: proc(features: []f64, rows: int, columns: int) {
	if rows == 0 || columns == 0 || len(features) != rows * columns {
		fail("invalid feature shape")
	}
	for value in features {
		if math.is_nan(value) || math.is_inf(value, 0) {
			fail("non-finite feature")
		}
	}
}

splitmix_mix :: proc(z: u64) -> u64 {
	z1 := (z ~ (z >> 30)) * 13787848793156543929
	z2 := (z1 ~ (z1 >> 27)) * 10723151780598845931
	return z2 ~ (z2 >> 31)
}

rng_next :: proc(r: ^Rng) -> u64 {
	r.state += SPLITMIX_GAMMA
	return splitmix_mix(r.state)
}

rng_below :: proc(r: ^Rng, n: u64) -> u64 {
	skip := (u64(0xFFFFFFFFFFFFFFFF) - n + 1) % n
	for {
		x := rng_next(r)
		if x >= skip {
			return x % n
		}
	}
	return 0
}

rng_shuffle :: proc(r: ^Rng, xs: []int) {
	i := len(xs)
	for i > 1 {
		j := int(rng_below(r, u64(i)))
		i -= 1
		if j != i {
			tmp := xs[i]
			xs[i] = xs[j]
			xs[j] = tmp
		}
	}
}

f64_sort_key :: proc(value: f64) -> u64 {
	b := transmute(u64)value
	mag := b & 0x7FFFFFFFFFFFFFFF
	if mag == 0 {
		return 0x8000000000000000
	}
	if (b >> 63) != 0 {
		return ~b
	}
	return b ~ 0x8000000000000000
}

threshold_between :: proc(low: f64, high: f64) -> f64 {
	return low * 0.5 + high * 0.5
}

leaf_node :: proc(value_offset: int) -> Node {
	return Node {
		threshold    = 0.0,
		feature      = LEAF_FEATURE,
		left         = 0,
		right        = 0,
		value_offset = u32(value_offset),
	}
}

internal_node :: proc(feature: int, threshold: f64, left: int, right: int) -> Node {
	return Node {
		threshold    = threshold,
		feature      = u32(feature),
		left         = u32(left),
		right        = u32(right),
		value_offset = 0,
	}
}

sample_count :: proc(rows: int, config: Config) -> int {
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

prepare_scratch :: proc(max_samples: int, columns: int, n_classes: int) -> Scratch {
	s: Scratch
	s.observations = make([dynamic]Observation, 0, max_samples)
	s.observations_tmp = make([]Observation, max_samples)
	s.radix_counts = make([]int, 2048)
	s.feature_order = make([dynamic]int, 0, columns)
	s.left_counts = make([]int, n_classes)
	s.totals = make([]int, n_classes)
	return s
}

draw_bag :: proc(rows: int, config: Config, rng: ^Rng) -> []int {
	indices := make([]int, sample_count(rows, config), context.allocator)
	if config.bootstrap {
		n := sample_count(rows, config)
		for i in 0..<n {
			indices[i] = int(rng_below(rng, u64(rows)))
		}
	} else {
		for i in 0..<rows {
			indices[i] = i
		}
	}
	return indices
}

RADIX_THRESHOLD :: 2048
RADIX_SIZE :: 2048
RADIX_MASK :: u64(2047)

observation_less :: proc(a, b: Observation) -> bool {
	if a.key != b.key {
		return a.key < b.key
	}
	return a.row < b.row
}

observation_row_less :: proc(a, b: Observation) -> bool {
	return a.row < b.row
}

radix_pass :: proc(src: []Observation, dst: []Observation, counts: []int, shift: u32, n: int) {
	for i in 0..<RADIX_SIZE {
		counts[i] = 0
	}
	for index in 0..<n {
		bucket := int((src[index].key >> shift) & RADIX_MASK)
		counts[bucket] += 1
	}
	total := 0
	for i in 0..<RADIX_SIZE {
		value := counts[i]
		counts[i] = total
		total += value
	}
	for index in 0..<n {
		item := src[index]
		bucket := int((item.key >> shift) & RADIX_MASK)
		position := counts[bucket]
		dst[position] = item
		counts[bucket] = position + 1
	}
}

radix_sort_observations :: proc(xs: []Observation, tmp: []Observation, counts: []int) {
	n := len(xs)
	if n < RADIX_THRESHOLD {
		slice.sort_by(xs, observation_less)
		return
	}
	radix_pass(xs, tmp, counts, 0, n)
	radix_pass(tmp, xs, counts, 11, n)
	radix_pass(xs, tmp, counts, 22, n)
	radix_pass(tmp, xs, counts, 33, n)
	radix_pass(xs, tmp, counts, 44, n)
	radix_pass(tmp, xs, counts, 55, n)
	start := 0
	for start < n {
		key := xs[start].key
		end := start + 1
		for end < n && xs[end].key == key {
			end += 1
		}
		if end - start > 1 && !(start == 0 && end == n) {
			slice.sort_by(xs[start:end], observation_row_less)
		}
		start = end
	}
}

fill_observations :: proc(scratch: ^Scratch, features: []f64, feature: int, columns: int, indices: []int) {
	clear(&scratch.observations)
	for row in indices {
		value := features[row * columns + feature]
		append(&scratch.observations, Observation{
			key   = f64_sort_key(value),
			value = value,
			row   = row,
		})
	}
	radix_sort_observations(scratch.observations[:], scratch.observations_tmp, scratch.radix_counts)
}

add_class_leaf :: proc(tree: ^Tree, totals: []int, total: int) -> int {
	offset := len(tree.values)
	total_f := f64(total)
	for count in totals {
		append(&tree.values, f64(count) / total_f)
	}
	append(&tree.nodes, leaf_node(offset))
	return len(tree.nodes) - 1
}

build_classifier_node :: proc(
	features: []f64,
	labels: []u64,
	columns: int,
	n_classes: int,
	indices: []int,
	depth: int,
	config: Config,
	rng: ^Rng,
	tree: ^Tree,
	scratch: ^Scratch,
) -> int {
	samples := len(indices)
	for class_index in 0..<n_classes {
		scratch.totals[class_index] = 0
	}
	for row in indices {
		label := int(labels[row])
		scratch.totals[label] += 1
	}
	min_leaf := config.min_samples_leaf
	depth_reached := config.max_depth > 0 && depth >= config.max_depth
	too_small := samples < config.min_samples_split || samples < min_leaf * 2
	pure := scratch.totals[int(labels[indices[0]])] == samples
	if pure || depth_reached || too_small {
		return add_class_leaf(tree, scratch.totals, samples)
	}

	clear(&scratch.feature_order)
	for feature in 0..<columns {
		append(&scratch.feature_order, feature)
	}
	rng_shuffle(rng, scratch.feature_order[:])
	candidates := columns
	if config.max_features != 0 && config.max_features < columns {
		candidates = config.max_features
	}

	samples_f := f64(samples)
	parent_score := 0.0
	for class_index in 0..<n_classes {
		value := f64(scratch.totals[class_index])
		parent_score += value * value / samples_f
	}
	best_score := parent_score
	best_feature := 0
	best_threshold := 0.0
	found := false

	for candidate in 0..<candidates {
		feature := scratch.feature_order[candidate]
		fill_observations(scratch, features, feature, columns, indices)
		for class_index in 0..<n_classes {
			scratch.left_counts[class_index] = 0
		}
		left_sq := 0.0
		right_sq := 0.0
		for class_index in 0..<n_classes {
			total := f64(scratch.totals[class_index])
			right_sq += total * total
		}
		for position in 0..<(samples - 1) {
			value := scratch.observations[position].value
			row := scratch.observations[position].row
			label := int(labels[row])
			before := scratch.left_counts[label]
			after := before + 1
			scratch.left_counts[label] = after
			before_f := f64(before)
			after_f := f64(after)
			left_sq += after_f * after_f - before_f * before_f
			right_before := f64(scratch.totals[label] - before)
			right_after := f64(scratch.totals[label] - after)
			right_sq += right_after * right_after - right_before * right_before
			next_value := scratch.observations[position + 1].value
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
	if !found {
		return add_class_leaf(tree, scratch.totals, samples)
	}

	left_pos := 0
	for index in 0..<samples {
		row := indices[index]
		value := features[row * columns + best_feature]
		if value <= best_threshold {
			if left_pos != index {
				tmp := indices[left_pos]
				indices[left_pos] = indices[index]
				indices[index] = tmp
			}
			left_pos += 1
		}
	}
	node_id := len(tree.nodes)
	append(&tree.nodes, leaf_node(0))
	left_id := build_classifier_node(features, labels, columns, n_classes, indices[:left_pos], depth + 1, config, rng, tree, scratch)
	right_id := build_classifier_node(features, labels, columns, n_classes, indices[left_pos:], depth + 1, config, rng, tree, scratch)
	tree.nodes[node_id] = internal_node(best_feature, best_threshold, left_id, right_id)
	return node_id
}

fit_classifier_tree :: proc(
	features: []f64,
	labels: []u64,
	columns: int,
	n_classes: int,
	rows: int,
	config: Config,
	seed: u64,
) -> Tree {
	rng := Rng{state = seed}
	indices := draw_bag(rows, config, &rng)
	tree: Tree
	tree.nodes = make([dynamic]Node)
	tree.values = make([dynamic]f64)
	scratch := prepare_scratch(sample_count(rows, config), columns, n_classes)
	build_classifier_node(features, labels, columns, n_classes, indices, 0, config, &rng, &tree, &scratch)
	return tree
}

prepare_regression_node :: proc(targets: []f64, indices: []int) -> (f64, f64, f64) {
	samples_f := f64(len(indices))
	sum := 0.0
	for row in indices {
		sum += targets[row]
	}
	mean := sum / samples_f
	centered_sum := 0.0
	centered_sq := 0.0
	for row in indices {
		delta := targets[row] - mean
		centered_sum += delta
		centered_sq += delta * delta
	}
	return mean, centered_sum, centered_sq
}

add_regression_leaf :: proc(tree: ^Tree, value: f64) -> int {
	offset := len(tree.values)
	append(&tree.values, value)
	append(&tree.nodes, leaf_node(offset))
	return len(tree.nodes) - 1
}

build_regressor_node :: proc(
	features: []f64,
	targets: []f64,
	columns: int,
	indices: []int,
	depth: int,
	config: Config,
	rng: ^Rng,
	tree: ^Tree,
	scratch: ^Scratch,
) -> int {
	samples := len(indices)
	mean, centered_sum, centered_sq := prepare_regression_node(targets, indices)
	min_leaf := config.min_samples_leaf
	depth_reached := config.max_depth > 0 && depth >= config.max_depth
	too_small := samples < config.min_samples_split || samples < min_leaf * 2
	if centered_sq <= 0.0 || depth_reached || too_small {
		return add_regression_leaf(tree, mean)
	}

	clear(&scratch.feature_order)
	for feature in 0..<columns {
		append(&scratch.feature_order, feature)
	}
	rng_shuffle(rng, scratch.feature_order[:])
	candidates := columns
	if config.max_features != 0 && config.max_features < columns {
		candidates = config.max_features
	}

	best_error := centered_sq
	best_feature := 0
	best_threshold := 0.0
	found := false

	for candidate in 0..<candidates {
		feature := scratch.feature_order[candidate]
		fill_observations(scratch, features, feature, columns, indices)
		left_sum := 0.0
		left_sq := 0.0
		for position in 0..<(samples - 1) {
			value := scratch.observations[position].value
			row := scratch.observations[position].row
			delta := targets[row] - mean
			left_sum += delta
			left_sq += delta * delta
			next_value := scratch.observations[position + 1].value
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
	if !found {
		return add_regression_leaf(tree, mean)
	}

	left_indices := make([dynamic]int, 0, samples)
	right_indices := make([dynamic]int, 0, samples)
	for row in indices {
		value := features[row * columns + best_feature]
		if value <= best_threshold {
			append(&left_indices, row)
		} else {
			append(&right_indices, row)
		}
	}
	node_id := len(tree.nodes)
	append(&tree.nodes, leaf_node(0))
	left_id := build_regressor_node(features, targets, columns, left_indices[:], depth + 1, config, rng, tree, scratch)
	right_id := build_regressor_node(features, targets, columns, right_indices[:], depth + 1, config, rng, tree, scratch)
	tree.nodes[node_id] = internal_node(best_feature, best_threshold, left_id, right_id)
	return node_id
}

fit_regressor_tree :: proc(
	features: []f64,
	targets: []f64,
	columns: int,
	rows: int,
	config: Config,
	seed: u64,
) -> Tree {
	rng := Rng{state = seed}
	indices := draw_bag(rows, config, &rng)
	tree: Tree
	tree.nodes = make([dynamic]Node)
	tree.values = make([dynamic]f64)
	scratch := prepare_scratch(sample_count(rows, config), columns, 0)
	build_regressor_node(features, targets, columns, indices, 0, config, &rng, &tree, &scratch)
	return tree
}

fit_worker :: proc(t: ^thread.Thread) {
	data := cast(^Tree_Worker_Data)t.data
	idx := data.worker
	for idx < data.config.trees {
		seed := data.config.seed + u64(idx)
		if data.is_reg {
			data.trees[idx] = fit_regressor_tree(data.features, data.targets, data.columns, data.rows, data.config, seed)
		} else {
			data.trees[idx] = fit_classifier_tree(data.features, data.labels, data.columns, data.n_classes, data.rows, data.config, seed)
		}
		idx += data.workers
	}
}

fit_classifier :: proc(
	features: []f64,
	labels: []u64,
	rows: int,
	columns: int,
	n_classes: int,
	config: Config,
) -> []Tree {
	validate_features(features, rows, columns)
	if config.threads <= 1 {
		rng := Rng{state = config.seed}
		scratch := prepare_scratch(sample_count(rows, config), columns, n_classes)
		trees := make([]Tree, config.trees)
		for tree_index in 0..<config.trees {
			indices := draw_bag(rows, config, &rng)
			tree: Tree
			tree.nodes = make([dynamic]Node)
			tree.values = make([dynamic]f64)
			build_classifier_node(features, labels, columns, n_classes, indices, 0, config, &rng, &tree, &scratch)
			trees[tree_index] = tree
		}
		return trees
	}
	workers := min(config.threads, config.trees)
	trees := make([]Tree, config.trees)
	data := make([]Tree_Worker_Data, workers)
	threads := make([]^thread.Thread, workers)
	for worker in 0..<workers {
		data[worker] = Tree_Worker_Data{
			features  = features,
			labels    = labels,
			columns   = columns,
			n_classes = n_classes,
			rows      = rows,
			config    = config,
			trees     = trees,
			worker    = worker,
			workers   = workers,
			is_reg    = false,
		}
		th := thread.create(fit_worker)
		th.data = &data[worker]
		th.user_index = worker
		th.init_context = context
		threads[worker] = th
		thread.start(th)
	}
	for th in threads {
		thread.join(th)
		thread.destroy(th)
	}
	return trees
}

fit_regressor :: proc(
	features: []f64,
	targets: []f64,
	rows: int,
	columns: int,
	config: Config,
) -> []Tree {
	validate_features(features, rows, columns)
	if config.threads <= 1 {
		rng := Rng{state = config.seed}
		scratch := prepare_scratch(sample_count(rows, config), columns, 0)
		trees := make([]Tree, config.trees)
		for tree_index in 0..<config.trees {
			indices := draw_bag(rows, config, &rng)
			tree: Tree
			tree.nodes = make([dynamic]Node)
			tree.values = make([dynamic]f64)
			build_regressor_node(features, targets, columns, indices, 0, config, &rng, &tree, &scratch)
			trees[tree_index] = tree
		}
		return trees
	}
	workers := min(config.threads, config.trees)
	trees := make([]Tree, config.trees)
	data := make([]Tree_Worker_Data, workers)
	threads := make([]^thread.Thread, workers)
	for worker in 0..<workers {
		data[worker] = Tree_Worker_Data{
			features = features,
			targets  = targets,
			columns  = columns,
			rows     = rows,
			config   = config,
			trees    = trees,
			worker   = worker,
			workers  = workers,
			is_reg   = true,
		}
		th := thread.create(fit_worker)
		th.data = &data[worker]
		th.user_index = worker
		th.init_context = context
		threads[worker] = th
		thread.start(th)
	}
	for th in threads {
		thread.join(th)
		thread.destroy(th)
	}
	return trees
}

leaf_for :: proc(tree: Tree, features: []f64, row: int, columns: int) -> int {
	base := row * columns
	node_id := 0
	for {
		node := tree.nodes[node_id]
		if node.feature == LEAF_FEATURE {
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

predict_proba :: proc(trees: []Tree, features: []f64, rows: int, columns: int, n_classes: int) -> []f64 {
	validate_features(features, rows, columns)
	output := make([]f64, rows * n_classes)
	trees_f := f64(len(trees))
	for row in 0..<rows {
		base := row * n_classes
		for tree in trees {
			offset := leaf_for(tree, features, row, columns)
			for class_index in 0..<n_classes {
				output[base + class_index] += tree.values[offset + class_index]
			}
		}
		for class_index in 0..<n_classes {
			output[base + class_index] /= trees_f
		}
	}
	return output
}

predict_worker :: proc(t: ^thread.Thread) {
	data := cast(^Vec_Worker_Data)t.data
	chunk := (data.rows + data.workers - 1) / data.workers
	start := data.worker * chunk
	if start >= data.rows {
		return
	}
	end := min(start + chunk, data.rows)
	trees_f := f64(len(data.trees))
	if data.is_reg {
		for row in start..<end {
			sum := 0.0
			for tree in data.trees {
				offset := leaf_for(tree, data.features, row, data.columns)
				sum += tree.values[offset]
			}
			data.output[row] = sum / trees_f
		}
		return
	}
	for row in start..<end {
		base := row * data.n_classes
		for tree in data.trees {
			offset := leaf_for(tree, data.features, row, data.columns)
			for class_index in 0..<data.n_classes {
				data.output[base + class_index] += tree.values[offset + class_index]
			}
		}
		for class_index in 0..<data.n_classes {
			data.output[base + class_index] /= trees_f
		}
	}
}

predict_proba_parallel :: proc(trees: []Tree, features: []f64, rows: int, columns: int, n_classes: int, threads: int) -> []f64 {
	if threads <= 1 || rows < 4096 {
		return predict_proba(trees, features, rows, columns, n_classes)
	}
	validate_features(features, rows, columns)
	workers := min(threads, rows)
	output := make([]f64, rows * n_classes)
	data := make([]Vec_Worker_Data, workers)
	ths := make([]^thread.Thread, workers)
	for worker in 0..<workers {
		data[worker] = Vec_Worker_Data{
			trees     = trees,
			features  = features,
			output    = output,
			rows      = rows,
			columns   = columns,
			n_classes = n_classes,
			worker    = worker,
			workers   = workers,
			is_reg    = false,
		}
		th := thread.create(predict_worker)
		th.data = &data[worker]
		th.user_index = worker
		th.init_context = context
		ths[worker] = th
		thread.start(th)
	}
	for th in ths {
		thread.join(th)
		thread.destroy(th)
	}
	return output
}

predict_labels :: proc(probs: []f64, rows: int, n_classes: int) -> []u64 {
	labels := make([]u64, rows)
	for row in 0..<rows {
		base := row * n_classes
		winner := 0
		best := probs[base]
		for class_index in 1..<n_classes {
			value := probs[base + class_index]
			if value > best {
				best = value
				winner = class_index
			}
		}
		labels[row] = u64(winner)
	}
	return labels
}

predict_values :: proc(trees: []Tree, features: []f64, rows: int, columns: int) -> []f64 {
	validate_features(features, rows, columns)
	output := make([]f64, rows)
	trees_f := f64(len(trees))
	for row in 0..<rows {
		sum := 0.0
		for tree in trees {
			offset := leaf_for(tree, features, row, columns)
			sum += tree.values[offset]
		}
		output[row] = sum / trees_f
	}
	return output
}

predict_values_parallel :: proc(trees: []Tree, features: []f64, rows: int, columns: int, threads: int) -> []f64 {
	if threads <= 1 || rows < 4096 {
		return predict_values(trees, features, rows, columns)
	}
	validate_features(features, rows, columns)
	workers := min(threads, rows)
	output := make([]f64, rows)
	data := make([]Vec_Worker_Data, workers)
	ths := make([]^thread.Thread, workers)
	for worker in 0..<workers {
		data[worker] = Vec_Worker_Data{
			trees    = trees,
			features = features,
			output   = output,
			rows     = rows,
			columns  = columns,
			worker   = worker,
			workers  = workers,
			is_reg   = true,
		}
		th := thread.create(predict_worker)
		th.data = &data[worker]
		th.user_index = worker
		th.init_context = context
		ths[worker] = th
		thread.start(th)
	}
	for th in ths {
		thread.join(th)
		thread.destroy(th)
	}
	return output
}

read_f64s :: proc(path: string) -> []f64 {
	f, err := os.open(path)
	if err != nil {
		fail("cannot open binary file")
	}
	defer os.close(f)
	size, serr := os.file_size(f)
	if serr != nil || size % 8 != 0 {
		fail("income binary file length")
	}
	count := int(size / 8)
	out := make([]f64, count)
	buf: [65536]byte
	offset: i64 = 0
	produced := 0
	for produced < count {
		take := min(len(buf) / 8, count - produced)
		n, rerr := os.read_at(f, buf[:take * 8], offset)
		if rerr != nil || n != take * 8 {
			fail("cannot read binary file")
		}
		for i in 0..<take {
			base := i * 8
			raw := u64(buf[base]) | (u64(buf[base + 1]) << 8) | (u64(buf[base + 2]) << 16) | (u64(buf[base + 3]) << 24) | (u64(buf[base + 4]) << 32) | (u64(buf[base + 5]) << 40) | (u64(buf[base + 6]) << 48) | (u64(buf[base + 7]) << 56)
			out[produced + i] = transmute(f64)raw
		}
		produced += take
		offset += i64(take * 8)
	}
	return out
}

parse_tsv :: proc(path: string) -> [][]f64 {
	data, derr := os.read_entire_file(path, context.allocator)
	if derr != nil {
		fail("cannot read TSV file")
	}
	text := string(data)
	lines, lerr := strings.split_lines(text)
	if lerr != nil {
		fail("cannot split TSV lines")
	}
	rows := make([dynamic][]f64)
	for line in lines {
		trimmed := strings.trim_space(line)
		if len(trimmed) == 0 {
			continue
		}
		fields, ferr := strings.fields(trimmed)
		if ferr != nil {
			fail("cannot split TSV fields")
		}
		row := make([]f64, len(fields))
		for field, index in fields {
			value, ok := strconv.parse_f64(field)
			if !ok || math.is_nan(value) || math.is_inf(value, 0) {
				fail("bad TSV number")
			}
			row[index] = value
		}
		append(&rows, row)
	}
	if len(rows) == 0 {
		fail("empty TSV table")
	}
	return rows[:]
}

parse_u64 :: proc(text: string) -> int {
	value, ok := strconv.parse_uint(text, 10)
	if !ok {
		fail("bad integer")
	}
	return int(value)
}

parse_f64 :: proc(text: string) -> f64 {
	value, ok := strconv.parse_f64(text)
	if !ok || math.is_nan(value) || math.is_inf(value, 0) {
		fail("bad float")
	}
	return value
}

parse_max_features :: proc(text: string, columns: int) -> int {
	if text == "sqrt" {
		count := int(math.floor(math.sqrt(f64(columns))))
		if count < 1 {
			return 1
		}
		return count
	}
	if text == "log2" {
		count := int(math.floor(math.log2(f64(columns))))
		if count < 1 {
			return 1
		}
		return count
	}
	return parse_u64(text)
}

write_text :: proc(path: string, text: string) {
	if err := os.write_entire_file(path, text); err != nil {
		fail("cannot write output file")
	}
}

write_f64_array :: proc(path: string, values: []f64) {
	b := strings.builder_make()
	strings.write_byte(&b, '[')
	for value, index in values {
		if index > 0 {
			strings.write_byte(&b, ',')
		}
		fmt.sbprintf(&b, "%.17g", value)
	}
	strings.write_byte(&b, ']')
	write_text(path, strings.to_string(b))
}

write_u64_array :: proc(path: string, values: []u64) {
	b := strings.builder_make()
	strings.write_byte(&b, '[')
	for value, index in values {
		if index > 0 {
			strings.write_byte(&b, ',')
		}
		fmt.sbprintf(&b, "%d", value)
	}
	strings.write_byte(&b, ']')
	write_text(path, strings.to_string(b))
}

write_timing :: proc(prefix: string, train_ns: i64, predict_ns: i64, train_rows: int, test_rows: int, features: int, trees: int) {
	text := fmt.tprintf("{{\"train_ns\":%d,\"predict_ns\":%d,\"oob_ns\":0,\"train_rows\":%d,\"test_rows\":%d,\"features\":%d,\"trees\":%d}}", train_ns, predict_ns, train_rows, test_rows, features, trees)
	write_text(fmt.tprintf("%s.timing.json", prefix), text)
}

run_binary :: proc(args: []string) {
	task := args[0]
	columns := parse_u64(args[14])
	threads := 1
	if len(args) == 16 {
		threads = parse_u64(args[15])
	}
	max_features := parse_max_features(args[6], columns)
	train_x := read_f64s(args[1])
	train_rows := len(train_x) / columns
	train_y_raw := read_f64s(args[2])
	if len(train_y_raw) != train_rows {
		fail("target length mismatch")
	}
	test_x := read_f64s(args[3])
	test_rows := len(test_x) / columns
	config := Config{
		trees             = parse_u64(args[5]),
		max_features      = max_features,
		max_depth         = parse_u64(args[7]),
		min_samples_leaf  = parse_u64(args[8]),
		min_samples_split = parse_u64(args[9]),
		bootstrap         = parse_u64(args[10]) == 1,
		sample_fraction   = parse_f64(args[11]),
		seed              = u64(parse_u64(args[12])),
		threads           = threads,
	}
	prefix := args[4]
	started := time.tick_now()
	if task == "classification-bin" {
		n_classes := parse_u64(args[13])
		labels := make([]u64, train_rows)
		for value, index in train_y_raw {
			if value < 0.0 || value != math.floor(value) {
				fail("non-integer label")
			}
			labels[index] = u64(int(value))
		}
		trees := fit_classifier(train_x, labels, train_rows, columns, n_classes, config)
		train_ns := time.duration_nanoseconds(time.tick_diff(started, time.tick_now()))
		started = time.tick_now()
		probabilities := predict_proba_parallel(trees, test_x, test_rows, columns, n_classes, threads)
		predict_ns := time.duration_nanoseconds(time.tick_diff(started, time.tick_now()))
		predicted_labels := predict_labels(probabilities, test_rows, n_classes)
		write_f64_array(fmt.tprintf("%s.probabilities.json", prefix), probabilities)
		write_u64_array(fmt.tprintf("%s.labels.json", prefix), predicted_labels)
		write_timing(prefix, train_ns, predict_ns, train_rows, test_rows, columns, config.trees)
	} else {
		trees := fit_regressor(train_x, train_y_raw, train_rows, columns, config)
		train_ns := time.duration_nanoseconds(time.tick_diff(started, time.tick_now()))
		started = time.tick_now()
		predictions := predict_values_parallel(trees, test_x, test_rows, columns, threads)
		predict_ns := time.duration_nanoseconds(time.tick_diff(started, time.tick_now()))
		write_f64_array(fmt.tprintf("%s.predictions.json", prefix), predictions)
		write_timing(prefix, train_ns, predict_ns, train_rows, test_rows, columns, config.trees)
	}
}

run_tsv :: proc(args: []string) {
	task := args[0]
	train := parse_tsv(args[1])
	test := parse_tsv(args[2])
	columns := len(train[0]) - 1
	if len(test[0]) != columns {
		fail("test shape mismatch")
	}
	threads := 1
	if len(args) == 14 {
		threads = parse_u64(args[13])
	}
	max_features := parse_max_features(args[5], columns)
	train_rows := len(train)
	test_rows := len(test)
	train_x := make([]f64, train_rows * columns)
	for row, row_index in train {
		for column in 0..<columns {
			train_x[row_index * columns + column] = row[column]
		}
	}
	test_x := make([]f64, test_rows * columns)
	for row, row_index in test {
		for column in 0..<columns {
			test_x[row_index * columns + column] = row[column]
		}
	}
	config := Config{
		trees             = parse_u64(args[4]),
		max_features      = max_features,
		max_depth         = parse_u64(args[6]),
		min_samples_leaf  = parse_u64(args[7]),
		min_samples_split = parse_u64(args[8]),
		bootstrap         = parse_u64(args[9]) == 1,
		sample_fraction   = parse_f64(args[10]),
		seed              = u64(parse_u64(args[11])),
		threads           = threads,
	}
	prefix := args[3]
	started := time.tick_now()
	if task == "classification" {
		n_classes := parse_u64(args[12])
		labels := make([]u64, train_rows)
		for row, row_index in train {
			value := row[columns]
			if value < 0.0 || value != math.floor(value) {
				fail("non-integer label")
			}
			labels[row_index] = u64(int(value))
		}
		trees := fit_classifier(train_x, labels, train_rows, columns, n_classes, config)
		train_ns := time.duration_nanoseconds(time.tick_diff(started, time.tick_now()))
		started = time.tick_now()
		probabilities := predict_proba_parallel(trees, test_x, test_rows, columns, n_classes, threads)
		predict_ns := time.duration_nanoseconds(time.tick_diff(started, time.tick_now()))
		predicted_labels := predict_labels(probabilities, test_rows, n_classes)
		write_f64_array(fmt.tprintf("%s.probabilities.json", prefix), probabilities)
		write_u64_array(fmt.tprintf("%s.labels.json", prefix), predicted_labels)
		write_timing(prefix, train_ns, predict_ns, train_rows, test_rows, columns, config.trees)
	} else {
		targets := make([]f64, train_rows)
		for row, row_index in train {
			targets[row_index] = row[columns]
		}
		trees := fit_regressor(train_x, targets, train_rows, columns, config)
		train_ns := time.duration_nanoseconds(time.tick_diff(started, time.tick_now()))
		started = time.tick_now()
		predictions := predict_values_parallel(trees, test_x, test_rows, columns, threads)
		predict_ns := time.duration_nanoseconds(time.tick_diff(started, time.tick_now()))
		write_f64_array(fmt.tprintf("%s.predictions.json", prefix), predictions)
		write_timing(prefix, train_ns, predict_ns, train_rows, test_rows, columns, config.trees)
	}
}

main :: proc() {
	args := os.args[1:]
	if len(args) == 0 {
		fail("usage")
	}
	if args[0] == "classification-bin" || args[0] == "regression-bin" {
		run_binary(args)
	} else {
		run_tsv(args)
	}
}

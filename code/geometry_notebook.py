"""Geometry functions copied from the read-only notebook, cell 20. Unused Drive resolver omitted."""
import gc
import time
from pathlib import Path
import numpy as np
EPS_DEDUP_PX = 1e-09
EPS_ANGLE_RAD = 1e-09
EPS_AREA_PX2 = 1e-12
EPS_TIE_PX = 1e-09
EPS_CUT_PX = 1e-11
CLEARANCE_AUDIT_ATOL_PX = 0.0001

def ensure_ccw_orientation(polygon_xy, edge_is_real=None):
    verts = np.asarray(polygon_xy, dtype=np.float64)
    if verts.ndim != 2 or verts.shape[1] != 2 or verts.shape[0] < 3:
        raise ValueError(f'polygon_xy phải có dạng (M, 2) với M >= 3, nhận {verts.shape}.')
    num_verts = verts.shape[0]
    flags = np.ones(num_verts, dtype=bool) if edge_is_real is None else np.asarray(edge_is_real, dtype=bool).copy()
    if flags.shape != (num_verts,):
        raise ValueError('edge_is_real phải có dạng (M,) khớp với polygon_xy.')
    if np.linalg.norm(verts[0] - verts[-1]) <= EPS_DEDUP_PX and num_verts > 3:
        verts = verts[:-1]
        flags = flags[:-1]
    next_verts = np.roll(verts, -1, axis=0)
    signed_twice_area = float(np.sum(verts[:, 0] * next_verts[:, 1] - verts[:, 1] * next_verts[:, 0]))
    if signed_twice_area < 0.0:
        verts = verts[::-1].copy()
        flags = np.roll(flags[::-1], -1).copy()
    return (verts.copy(), flags)

def sanitize_polygon_boundary(polygon_xy, edge_is_real):
    verts = np.asarray(polygon_xy, dtype=np.float64).copy()
    flags = np.asarray(edge_is_real, dtype=bool).copy()
    changed = True
    while changed and verts.shape[0] >= 3:
        changed = False
        num_verts = verts.shape[0]
        keep_verts = []
        keep_flags = []
        for idx in range(num_verts):
            next_idx = (idx + 1) % num_verts
            if np.linalg.norm(verts[next_idx] - verts[idx]) > EPS_DEDUP_PX:
                keep_verts.append(verts[idx])
                keep_flags.append(bool(flags[idx]))
            else:
                changed = True
        if len(keep_verts) < 3:
            break
        verts = np.asarray(keep_verts, dtype=np.float64)
        flags = np.asarray(keep_flags, dtype=bool)
        num_verts = verts.shape[0]
        if np.linalg.norm(verts[0] - verts[-1]) <= EPS_DEDUP_PX and num_verts > 3:
            verts = verts[:-1]
            flags = flags[:-1]
            num_verts = verts.shape[0]
            changed = True
        new_verts = []
        new_flags = []
        for idx in range(num_verts):
            prev_pt = verts[(idx - 1) % num_verts] if len(new_verts) == 0 else new_verts[-1]
            prev_flag = bool(flags[(idx - 1) % num_verts]) if len(new_verts) == 0 else new_flags[-1]
            curr_pt = verts[idx]
            curr_flag = bool(flags[idx])
            next_pt = verts[(idx + 1) % num_verts]
            vec_in = curr_pt - prev_pt
            vec_out = next_pt - curr_pt
            len_in = float(np.linalg.norm(vec_in))
            len_out = float(np.linalg.norm(vec_out))
            if len_in <= EPS_DEDUP_PX or len_out <= EPS_DEDUP_PX:
                changed = True
                continue
            unit_in = vec_in / len_in
            unit_out = vec_out / len_out
            cross_val = float(unit_in[0] * unit_out[1] - unit_in[1] * unit_out[0])
            dot_val = float(np.dot(unit_in, unit_out))
            if abs(cross_val) <= EPS_ANGLE_RAD and dot_val > 0.0 and (prev_flag == curr_flag):
                changed = True
                continue
            new_verts.append(curr_pt)
            new_flags.append(curr_flag)
        if 3 <= len(new_verts) < num_verts:
            verts = np.asarray(new_verts, dtype=np.float64)
            flags = np.asarray(new_flags, dtype=bool)
        elif len(new_verts) < 3:
            break
    return (verts, flags)

def compute_point_to_segments_distance(point_xy, seg_starts_xy, seg_ends_xy):
    if seg_starts_xy.shape[0] == 0:
        return float(np.inf)
    pt = np.asarray(point_xy, dtype=np.float64).reshape(1, 2)
    seg_vecs = seg_ends_xy - seg_starts_xy
    seg_len_sq = np.sum(seg_vecs * seg_vecs, axis=1)
    diff = pt - seg_starts_xy
    proj = np.where(seg_len_sq > EPS_AREA_PX2, np.sum(diff * seg_vecs, axis=1) / np.where(seg_len_sq > EPS_AREA_PX2, seg_len_sq, 1.0), 0.0)
    proj_clamped = np.clip(proj, 0.0, 1.0)[:, None]
    closest_pts = seg_starts_xy + proj_clamped * seg_vecs
    return float(np.min(np.linalg.norm(pt - closest_pts, axis=1)))

def is_point_strictly_inside_polygon(point_xy, polygon_xy):
    min_dist_px = compute_point_to_segments_distance(point_xy, polygon_xy, np.roll(polygon_xy, -1, axis=0))
    if min_dist_px <= EPS_CUT_PX:
        return False
    px, py = (float(point_xy[0]), float(point_xy[1]))
    x0, y0 = (polygon_xy[:, 0], polygon_xy[:, 1])
    x1, y1 = (np.roll(x0, -1), np.roll(y0, -1))
    cond = (y0 > py) != (y1 > py)
    x_intersect = np.where(cond, x0 + (py - y0) * (x1 - x0) / np.where(cond, y1 - y0, 1.0), -np.inf)
    return int(np.sum(cond & (px < x_intersect))) % 2 == 1

def identify_reflex_vertices(polygon_xy):
    prev_verts = np.roll(polygon_xy, 1, axis=0)
    next_verts = np.roll(polygon_xy, -1, axis=0)
    vec_in = polygon_xy - prev_verts
    vec_out = next_verts - polygon_xy
    cross_prod = vec_in[:, 0] * vec_out[:, 1] - vec_in[:, 1] * vec_out[:, 0]
    denom = np.maximum(np.linalg.norm(vec_in, axis=1) * np.linalg.norm(vec_out, axis=1), EPS_AREA_PX2)
    sin_turn = cross_prod / denom
    return np.flatnonzero((cross_prod < -EPS_AREA_PX2) & (sin_turn < -EPS_ANGLE_RAD))

def select_closest_reflex_vertex(polygon_xy, reflex_indices, point_xy):
    dists = np.linalg.norm(polygon_xy[reflex_indices] - point_xy.reshape(1, 2), axis=1)
    min_dist = float(np.min(dists))
    cand_positions = np.flatnonzero(dists <= min_dist + EPS_TIE_PX)
    if cand_positions.shape[0] == 1:
        return int(reflex_indices[cand_positions[0]])
    best_idx = -1
    best_key = None
    for pos in cand_positions:
        v_idx = int(reflex_indices[pos])
        key = (round(float(polygon_xy[v_idx, 0]), 12), round(float(polygon_xy[v_idx, 1]), 12), v_idx)
        if best_key is None or key < best_key:
            best_key = key
            best_idx = v_idx
    return best_idx

def clip_polygon_with_halfplane(polygon_xy, edge_is_real, v_star_xy, point_xy):
    diff_p = point_xy - v_star_xy
    dist_p = float(np.linalg.norm(diff_p))
    if dist_p <= EPS_DEDUP_PX:
        raise ValueError('Đỉnh lõm v* trùng với điểm đo p.')
    normal_vec = diff_p / dist_p
    tangent_vec = np.array([normal_vec[1], -normal_vec[0]], dtype=np.float64)
    rel_verts = polygon_xy - v_star_xy.reshape(1, 2)
    h_vals = rel_verts @ normal_vec
    s_vals = rel_verts @ tangent_vec
    on_line_mask = np.abs(h_vals) <= EPS_CUT_PX
    h_vals = np.where(on_line_mask, 0.0, h_vals)
    verts_adjusted = polygon_xy.copy()
    if np.any(on_line_mask):
        verts_adjusted[on_line_mask] = v_star_xy.reshape(1, 2) + s_vals[on_line_mask, None] * tangent_vec.reshape(1, 2)
    num_verts = verts_adjusted.shape[0]
    line_s_coords = []
    upper_edges = []
    collinear_line_edges = []
    for idx in range(num_verts):
        next_idx = (idx + 1) % num_verts
        h0, h1 = (float(h_vals[idx]), float(h_vals[next_idx]))
        s0, s1 = (float(s_vals[idx]), float(s_vals[next_idx]))
        flag = bool(edge_is_real[idx])
        if h0 == 0.0:
            line_s_coords.append(s0)
        if h1 == 0.0:
            line_s_coords.append(s1)
        if h0 > 0.0 and h1 > 0.0:
            upper_edges.append((('pos', idx), ('pos', next_idx), flag))
        elif h0 > 0.0 and h1 == 0.0:
            upper_edges.append((('pos', idx), ('line', s1), flag))
        elif h0 == 0.0 and h1 > 0.0:
            upper_edges.append((('line', s0), ('pos', next_idx), flag))
        elif h0 > 0.0 and h1 < 0.0:
            s_cross = s0 + h0 / (h0 - h1) * (s1 - s0)
            line_s_coords.append(s_cross)
            upper_edges.append((('pos', idx), ('line', s_cross), flag))
        elif h0 < 0.0 and h1 > 0.0:
            s_cross = s0 + h0 / (h0 - h1) * (s1 - s0)
            line_s_coords.append(s_cross)
            upper_edges.append((('line', s_cross), ('pos', next_idx), flag))
        elif h0 == 0.0 and h1 == 0.0:
            collinear_line_edges.append((s0, s1, flag))
    if not line_s_coords:
        return sanitize_polygon_boundary(polygon_xy, edge_is_real)
    sorted_s = np.sort(np.asarray(line_s_coords, dtype=np.float64))
    unique_s = [float(sorted_s[0])]
    for s_val in sorted_s[1:]:
        if float(s_val) - unique_s[-1] > EPS_DEDUP_PX:
            unique_s.append(float(s_val))
    s_nodes = np.asarray(unique_s, dtype=np.float64)
    num_line_nodes = s_nodes.shape[0]
    node_coords = {j: v_star_xy + s_nodes[j] * tangent_vec for j in range(num_line_nodes)}

    def resolve_node_id(node_desc):
        kind, val = node_desc
        if kind == 'line':
            return int(np.argmin(np.abs(s_nodes - float(val))))
        orig_idx = int(val)
        nid = num_line_nodes + orig_idx
        if nid not in node_coords:
            node_coords[nid] = verts_adjusted[orig_idx]
        return nid
    directed_edges = []
    for u_desc, v_desc, flag in upper_edges:
        u_id, v_id = (resolve_node_id(u_desc), resolve_node_id(v_desc))
        if u_id != v_id:
            directed_edges.append((u_id, v_id, flag))
    for j in range(num_line_nodes - 1):
        s_mid = 0.5 * (float(s_nodes[j]) + float(s_nodes[j + 1]))
        matched_collinear = False
        keep_collinear = False
        collinear_flag = False
        for c_s0, c_s1, c_flag in collinear_line_edges:
            if min(c_s0, c_s1) - EPS_DEDUP_PX <= s_mid <= max(c_s0, c_s1) + EPS_DEDUP_PX:
                matched_collinear = True
                if c_s1 > c_s0 + EPS_DEDUP_PX:
                    keep_collinear = True
                    collinear_flag = c_flag
                break
        if matched_collinear:
            if keep_collinear:
                directed_edges.append((j, j + 1, collinear_flag))
        else:
            mid_pt = v_star_xy + s_mid * tangent_vec
            if is_point_strictly_inside_polygon(mid_pt, verts_adjusted):
                directed_edges.append((j, j + 1, False))
    outgoing_map = {}
    for edge_idx, (u_id, _, _) in enumerate(directed_edges):
        outgoing_map.setdefault(u_id, []).append(edge_idx)
    visited_edges = set()
    candidate_cycles = []
    for start_edge_idx in range(len(directed_edges)):
        if start_edge_idx in visited_edges:
            continue
        cycle_edge_indices = []
        curr_edge_idx = start_edge_idx
        while curr_edge_idx not in visited_edges:
            visited_edges.add(curr_edge_idx)
            cycle_edge_indices.append(curr_edge_idx)
            u_id, v_id, _ = directed_edges[curr_edge_idx]
            candidates = outgoing_map.get(v_id, [])
            if not candidates:
                break
            if len(candidates) == 1:
                curr_edge_idx = candidates[0]
            else:
                u_pt, v_pt = (node_coords[u_id], node_coords[v_id])
                back_angle = float(np.arctan2(u_pt[1] - v_pt[1], u_pt[0] - v_pt[0]))
                best_next_edge = -1
                best_cw_delta = np.inf
                for cand_idx in candidates:
                    if cand_idx in visited_edges and cand_idx != start_edge_idx:
                        continue
                    w_pt = node_coords[directed_edges[cand_idx][1]]
                    out_angle = float(np.arctan2(w_pt[1] - v_pt[1], w_pt[0] - v_pt[0]))
                    cw_delta = (back_angle - out_angle) % (2.0 * np.pi)
                    if cw_delta <= 1e-12:
                        cw_delta += 2.0 * np.pi
                    if cw_delta < best_cw_delta:
                        best_cw_delta = cw_delta
                        best_next_edge = cand_idx
                if best_next_edge == -1:
                    break
                curr_edge_idx = best_next_edge
            if curr_edge_idx == start_edge_idx:
                break
        if len(cycle_edge_indices) >= 3:
            start_nodes = [directed_edges[e_i][0] for e_i in cycle_edge_indices]
            last_target = directed_edges[cycle_edge_indices[-1]][1]
            if last_target in start_nodes:
                loop_edges = cycle_edge_indices[start_nodes.index(last_target):]
                if len(loop_edges) >= 3:
                    cyc_verts = np.asarray([node_coords[directed_edges[e_i][0]] for e_i in loop_edges], dtype=np.float64)
                    cyc_flags = np.asarray([directed_edges[e_i][2] for e_i in loop_edges], dtype=bool)
                    cyc_verts, cyc_flags = sanitize_polygon_boundary(cyc_verts, cyc_flags)
                    if cyc_verts.shape[0] >= 3:
                        candidate_cycles.append((cyc_verts, cyc_flags))
    if not candidate_cycles:
        raise RuntimeError('Không tìm thấy chu trình hợp lệ sau phép cắt nửa mặt phẳng.')
    for cyc_verts, cyc_flags in candidate_cycles:
        next_v = np.roll(cyc_verts, -1, axis=0)
        area2 = float(np.sum(cyc_verts[:, 0] * next_v[:, 1] - cyc_verts[:, 1] * next_v[:, 0]))
        if area2 > EPS_AREA_PX2 and is_point_strictly_inside_polygon(point_xy, cyc_verts):
            return (cyc_verts, cyc_flags)
    best_idx = 0
    best_score = -np.inf
    for idx, (cyc_verts, _) in enumerate(candidate_cycles):
        next_v = np.roll(cyc_verts, -1, axis=0)
        area2 = float(np.sum(cyc_verts[:, 0] * next_v[:, 1] - cyc_verts[:, 1] * next_v[:, 0]))
        score = (1000000.0 if is_point_strictly_inside_polygon(point_xy, cyc_verts) else 0.0) + area2
        if score > best_score:
            best_score = score
            best_idx = idx
    return ensure_ccw_orientation(*candidate_cycles[best_idx])

def compute_inward_halfspace_representation(polygon_xy):
    next_verts = np.roll(polygon_xy, -1, axis=0)
    edge_vecs = next_verts - polygon_xy
    edge_lengths = np.maximum(np.linalg.norm(edge_vecs, axis=1, keepdims=True), EPS_DEDUP_PX)
    inward_normals = np.column_stack((-edge_vecs[:, 1], edge_vecs[:, 0])) / edge_lengths
    offsets = np.sum(inward_normals * polygon_xy, axis=1)
    return (inward_normals, offsets)

def shrink_polygon_around_point(raw_boundary_xy, point_xy):
    p_xy = np.asarray(point_xy, dtype=np.float64).reshape(2)
    omega_0, flags_0 = ensure_ccw_orientation(raw_boundary_xy)
    omega_0, flags_0 = sanitize_polygon_boundary(omega_0, flags_0)
    if not is_point_strictly_inside_polygon(p_xy, omega_0):
        raise ValueError('Điểm đo p phải nằm chặt trong phần trong của đa giác gốc.')
    r_raw_px = compute_point_to_segments_distance(p_xy, omega_0, np.roll(omega_0, -1, axis=0))
    curr_poly, curr_flags = (omega_0.copy(), flags_0.copy())
    cut_count = 0
    max_iters = max(5000, omega_0.shape[0] + 100)
    for _ in range(max_iters):
        reflex_indices = identify_reflex_vertices(curr_poly)
        if reflex_indices.shape[0] == 0:
            break
        v_star_idx = select_closest_reflex_vertex(curr_poly, reflex_indices, p_xy)
        v_star_xy = curr_poly[v_star_idx].copy()
        next_poly, next_flags = clip_polygon_with_halfplane(curr_poly, curr_flags, v_star_xy, p_xy)
        curr_poly, curr_flags = sanitize_polygon_boundary(next_poly, next_flags)
        cut_count += 1
    final_next = np.roll(curr_poly, -1, axis=0)
    r_inscribed_px = compute_point_to_segments_distance(p_xy, curr_poly, final_next)
    r_circumscribed_px = float(np.max(np.linalg.norm(curr_poly - p_xy.reshape(1, 2), axis=1)))
    cut_mask = ~curr_flags
    d_cut_min_px = compute_point_to_segments_distance(p_xy, curr_poly[cut_mask], final_next[cut_mask]) if np.any(cut_mask) else float(np.inf)
    f_normals, f_offsets = compute_inward_halfspace_representation(curr_poly)
    is_convex = identify_reflex_vertices(curr_poly).shape[0] == 0
    f_at_p = float(np.max(f_offsets - f_normals @ p_xy))
    is_valid_convex_domain = bool(is_convex and f_at_p < 0.0 and (abs(r_inscribed_px - r_raw_px) <= CLEARANCE_AUDIT_ATOL_PX))
    return {'convex_polygon_xy': curr_poly, 'edge_is_real': curr_flags, 'cut_count': int(cut_count), 'r_raw_px': float(r_raw_px), 'r_inscribed_px': float(r_inscribed_px), 'R_circumscribed_px': float(r_circumscribed_px), 'd_cut_min_px': float(d_cut_min_px), 'lipschitz_L': float(2.0 * r_circumscribed_px ** 2 / max(r_inscribed_px, EPS_CUT_PX)), 'F_normals': f_normals, 'F_offsets': f_offsets, 'f_at_p': f_at_p, 'is_valid': is_valid_convex_domain}

def build_dataset_convex_domains(boundaries_file, points_file, output_file):
    t_start = time.perf_counter()
    with np.load(boundaries_file, allow_pickle=True) as b_arch, np.load(points_file, allow_pickle=True) as p_arch:
        boundary_records = b_arch['data']
        point_records = p_arch['data']
    if len(boundary_records) != len(point_records):
        raise ValueError(f'Lệch số bản ghi: boundaries={len(boundary_records)}, points={len(point_records)}')
    convex_records = np.empty(len(boundary_records), dtype=object)
    total_polygons = valid_count = invalid_count = failed_count = zero_width_count = 0
    cut_counts, vertex_counts, lipschitz_values = ([], [], [])
    for rec_idx, (b_rec, p_rec) in enumerate(zip(boundary_records, point_records)):
        if str(b_rec['roi_id']) != str(p_rec['roi_id']) or int(b_rec['stage']) != int(p_rec['stage']):
            raise ValueError(f'Lệch định danh bản ghi tại chỉ số {rec_idx}')
        comp_count = int(p_rec['component_count'])
        if comp_count == 0:
            zero_width_count += 1
            convex_records[rec_idx] = {'series': p_rec['series'], 'tif_name': p_rec['tif_name'], 'roi_id': p_rec['roi_id'], 'stage': int(p_rec['stage']), 'roi_start_xy': p_rec['roi_start_xy'], 'roi_end_xy': p_rec['roi_end_xy'], 'roi_center_xy': p_rec['roi_center_xy'], 'component_count': 0, 'crack_width_px': np.float32(0.0), 'convex_domains': []}
            continue
        comp_domains = []
        for boundary_xy, pt_xy in zip(b_rec['intersecting_boundaries'], p_rec['measurement_points_xy']):
            total_polygons += 1
            try:
                domain_res = shrink_polygon_around_point(boundary_xy, pt_xy)
                domain_res['measurement_point_xy'] = np.asarray(pt_xy, dtype=np.float64)
                domain_res['error'] = None
            except Exception as exc:
                failed_count += 1
                domain_res = {'measurement_point_xy': np.asarray(pt_xy, dtype=np.float64), 'is_valid': False, 'error': f'{type(exc).__name__}: {exc}'}
            comp_domains.append(domain_res)
            if domain_res['is_valid']:
                valid_count += 1
                cut_counts.append(domain_res['cut_count'])
                vertex_counts.append(domain_res['convex_polygon_xy'].shape[0])
                lipschitz_values.append(domain_res['lipschitz_L'])
            elif domain_res['error'] is None:
                invalid_count += 1
        convex_records[rec_idx] = {'series': p_rec['series'], 'tif_name': p_rec['tif_name'], 'roi_id': p_rec['roi_id'], 'stage': int(p_rec['stage']), 'roi_start_xy': p_rec['roi_start_xy'], 'roi_end_xy': p_rec['roi_end_xy'], 'roi_center_xy': p_rec['roi_center_xy'], 'component_count': comp_count, 'crack_width_px': p_rec['crack_width_px'], 'convex_domains': comp_domains}
        if (rec_idx + 1) % PROGRESS_LOG_INTERVAL == 0:
            gc.collect()
            print(f'Đã xử lý {rec_idx + 1}/{len(boundary_records)} patch...')
    del boundary_records, point_records
    gc.collect()
    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_path, data=convex_records)
    elapsed_s = time.perf_counter() - t_start
    file_size_mb = output_path.stat().st_size / 1024 ** 2
    print(f'Hoàn tất sau {elapsed_s:.1f}s | patches={len(convex_records)} (w=0: {zero_width_count})')
    print(f'Đa giác={total_polygons} | hợp lệ={valid_count} | không đạt={invalid_count} | lỗi={failed_count}')
    if valid_count > 0:
        cuts_arr = np.asarray(cut_counts)
        verts_arr = np.asarray(vertex_counts)
        lip_arr = np.asarray(lipschitz_values)
        print(f'Số bước cắt K: median={np.median(cuts_arr):.1f}, p95={np.percentile(cuts_arr, 95):.1f}, max={cuts_arr.max()}')
        print(f'Số đỉnh Omega_K: median={np.median(verts_arr):.1f}, p95={np.percentile(verts_arr, 95):.1f}, max={verts_arr.max()}')
        print(f'Hằng số Lipschitz L: median={np.median(lip_arr):.1f}, p95={np.percentile(lip_arr, 95):.1f}, max={lip_arr.max():.1f}')
    print(f'Đã lưu -> {output_path} ({file_size_mb:.2f} MB)')
    return output_path

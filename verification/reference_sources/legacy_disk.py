#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Tái lập Algorithm 1 (Nhánh và Cận) cho đĩa tròn đơn vị.

Bài toán báo cáo:
    F(x1,x2) = x1**2 + x2**2 - 1
    p = (0.2,0.3), epsilon = 0.1
    W(p;theta) = 2*sqrt(1 - ||p||**2 + (p dot tau(theta))**2)

Quy tắc phân vùng trong báo cáo:
    * Bắt đầu bằng toàn bộ S^1, góc đại diện 0, rad = 2.
    * Vùng cha rad = 2: chia ba cung 120 độ, chọn trung điểm.
    * Vùng cha rad = 1: chia ba cung bằng nhau, đại diện a + delta.
    * Vùng cha rad <= 0.5: chia đôi cung, đại diện a + delta.
      Trong đó delta = 2*asin(q/4), q = bán kính vùng cha.

Bán kính của MỖI vùng con được tính từ khoảng cách Euclid thực tế,
KHÔNG gán cứng bằng q/2; phép kiểm tra xác nhận quy tắc chia.

Chạy:
    python algorithm1_thuc_nghiem.py
    python algorithm1_thuc_nghiem.py --out ket_qua --plot
    python algorithm1_thuc_nghiem.py --epsilon 0.05 --out ket_qua_005

Không yêu cầu thư viện ngoài cho phần tính và xuất CSV/JSON.
Chỉ chức năng --plot yêu cầu matplotlib.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

P_X = 0.2
P_Y = 0.3
TAU = 2.0 * math.pi
ABS_TOL = 5e-10


@dataclass(frozen=True)
class Region:
    id: int
    left: float                 # radian
    right: float                # radian
    theta: float                # hướng đại diện, radian
    radius: float               # bán kính Euclid, đo thật từ hướng đại diện
    upper: float                # W(p;theta)
    lower: float                # upper - L*radius
    depth: int
    parent_id: int | None


def width(theta: float) -> float:
    """Tính độ rộng bằng hai nghiệm giao với đường tròn đơn vị."""
    dot = P_X * math.cos(theta) + P_Y * math.sin(theta)
    return 2.0 * math.sqrt(1.0 - (P_X**2 + P_Y**2) + dot**2)


def chord_distance(angle_a: float, angle_b: float) -> float:
    """Khoảng cách Euclid giữa hai hướng đơn vị (dây cung)."""
    return 2.0 * abs(math.sin((angle_a - angle_b) / 2.0))


def actual_radius(left: float, right: float, theta: float) -> float:
    """Bán kính của một cung <= 180 độ với đại diện nằm trong cung."""
    assert -ABS_TOL <= theta - left <= (right-left) + ABS_TOL
    assert right - left <= math.pi + ABS_TOL
    return max(chord_distance(theta, left), chord_distance(theta, right))


def new_region(idx: int, left: float, right: float, theta: float,
               depth: int, parent_id: int | None, L: float) -> Region:
    radius = actual_radius(left, right, theta)
    U = width(theta)
    return Region(idx, left, right, theta, radius, U, U - L*radius,
                  depth, parent_id)


def split_region(parent: Region, next_id: int, L: float) -> list[Region]:
    """Chia vùng cha thành 2/3 cung con phủ kín, bán kính đúng q/2."""
    q = parent.radius
    if parent.depth == 0:
        # S^1 có rad=2; ba cung 120 độ, hướng đại diện là trung điểm.
        count = 3
        use_midpoint = True
    elif parent.depth == 1:
        # Cung 120 độ rad=1: ba cung 40 độ, đại diện lệch trung điểm.
        count = 3
        use_midpoint = False
    else:
        # Các cung sâu hơn rad<=0.5: chia đôi cung.
        count = 2
        use_midpoint = False

    delta = 2.0 * math.asin(q / 4.0)
    step = (parent.right - parent.left) / count
    children = []
    for i in range(count):
        a = parent.left + i*step
        b = parent.right if i == count-1 else parent.left+(i+1)*step
        theta = (a+b)/2.0 if use_midpoint else a+delta
        region = new_region(next_id+i, a, b, theta,
                            parent.depth+1, parent.id, L)
        if not math.isclose(region.radius, q/2.0, rel_tol=0, abs_tol=ABS_TOL):
            raise AssertionError(
                f"Sai bán kính vùng {region.id}: {region.radius} != {q/2}")
        children.append(region)

    # Kiểm tra không tạo khoảng trống và không làm mất hướng nào trong vùng cha.
    assert math.isclose(children[0].left, parent.left, abs_tol=ABS_TOL)
    assert math.isclose(children[-1].right, parent.right, abs_tol=ABS_TOL)
    for u, v in zip(children, children[1:]):
        assert math.isclose(u.right, v.left, abs_tol=ABS_TOL)
    return children


def state_row(k: int, active: list[Region]) -> tuple[dict, Region]:
    # min là chọn cận dưới nhỏ nhất (quy tắc dòng 10).
    selected = min(active, key=lambda d: d.lower)
    # Cận trên là hướng đại diện tốt nhất trong các vùng ĐANG xét,
    # KHÔNG dùng incumbent: giữ đúng mã giả bài báo.
    best = min(active, key=lambda d: d.upper)
    lower = selected.lower
    upper = best.upper
    if not lower <= upper + ABS_TOL:
        raise AssertionError('Cận dưới toàn cục vượt quá cận trên.')
    row = dict(
        k=k, N=len(active), upper=upper, lower=lower, gap=upper-lower,
        best_theta_deg=math.degrees(best.theta) % 360.0,
        best_region_id=best.id,
        split_region_id=selected.id,
        split_interval_left_deg=math.degrees(selected.left),
        split_interval_right_deg=math.degrees(selected.right),
        split_radius=selected.radius,
        split_depth=selected.depth,
    )
    return row, selected


def run(epsilon: float) -> tuple[dict, list[dict], list[dict], list[dict]]:
    if not epsilon > 0:
        raise ValueError('epsilon phải là một số dương')
    norm_p = math.hypot(P_X, P_Y)
    r, R = 1.0-norm_p, 1.0+norm_p
    L = 2*R**2/r

    # Khởi tạo D0={S1}, tau_D0=(1,0) và rad(S1)=2.
    U0 = width(0.0)
    initial = Region(0, 0.0, TAU, 0.0, 2.0, U0, U0-2*L, 0, None)
    active = [initial]
    all_regions = [initial]
    next_id = 1
    history: list[dict] = []
    split_history: list[dict] = []

    # Nghiệm giải tích chỉ dùng KIỂM CHỨNG, tuyệt đối không dùng
    # để chọn vùng, tính cận hay quyết định dừng thuật toán.
    exact = 2.0 * math.sqrt(1.0 - norm_p**2)
    k = 0
    while True:
        row, selected = state_row(k, active)
        # Kiểm tra độc lập bất biến: lower <= W(p) <= upper.
        assert row['lower'] <= exact + ABS_TOL <= row['upper'] + ABS_TOL
        history.append(row)
        if row['gap'] <= epsilon:
            break
        if k >= 100000:
            raise RuntimeError('Quá 100000 lần chia; kiểm tra quy tắc cận và vùng.')

        children = split_region(selected, next_id, L)
        next_id += len(children)
        split_history.append(dict(
            k_from=k, parent_id=selected.id,
            parent_left_deg=math.degrees(selected.left),
            parent_right_deg=math.degrees(selected.right),
            parent_radius=selected.radius,
            children_ids=[c.id for c in children],
        ))
        # Dòng 12: bỏ vùng cha, thêm các vùng con; các vùng khác được giữ lại.
        active.remove(selected)
        active.extend(children)
        all_regions.extend(children)
        k += 1

    best_theta = math.radians(history[-1]['best_theta_deg'])
    actual_error = width(best_theta)-exact
    assert -ABS_TOL <= actual_error <= history[-1]['gap']+ABS_TOL
    assert history[-1]['gap'] <= epsilon
    assert len(active) == 1 + sum(len(x['children_ids'])-1 for x in split_history)

    summary = dict(
        p=[P_X,P_Y], epsilon=epsilon, r=r, R=R, L=L,
        split_count=k, active_regions=len(active), total_regions=len(all_regions),
        theta_deg=history[-1]['best_theta_deg'],
        theta_vector=[math.cos(best_theta),math.sin(best_theta)],
        W_algorithm=history[-1]['upper'],
        W_exact=exact,
        actual_error=actual_error,
        lower_bound=history[-1]['lower'],
        upper_bound=history[-1]['upper'],
        gap=history[-1]['gap'],
    )
    return summary, history, [asdict(d) for d in all_regions], split_history


def save_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def make_plot(path: Path, history: list[dict], epsilon: float) -> None:
    import matplotlib.pyplot as plt
    steps = [h['k'] for h in history]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(steps, [h['upper'] for h in history], label='Upper bound')
    ax.plot(steps, [h['lower'] for h in history], label='Lower bound')
    ax.set_xlabel('Iteration k')
    ax.set_ylabel('Width')
    ax.set_title('Algorithm 1: global bounds')
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(path/'algorithm1_bounds_reproduced.png', dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(steps, [h['gap'] for h in history], label='Gap')
    ax.axhline(epsilon, linestyle='--', label='epsilon')
    ax.set_xlabel('Iteration k')
    ax.set_ylabel('Upper bound - lower bound')
    ax.set_title('Algorithm 1: stopping certificate')
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(path/'algorithm1_gap_reproduced.png', dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description='Tái lập ví dụ Algorithm 1 trong báo cáo.')
    parser.add_argument('--epsilon', type=float, default=0.1,
                        help='Ngưỡng dừng theo gap (mặc định 0.1).')
    parser.add_argument('--out', type=Path, default=Path('algorithm1_output'),
                        help='Thư mục lưu kết quả (mặc định algorithm1_output).')
    parser.add_argument('--plot', action='store_true', help='Xuất 2 đồ thị; yêu cầu matplotlib.')
    args = parser.parse_args()

    summary, history, regions, splits = run(args.epsilon)
    args.out.mkdir(parents=True, exist_ok=True)
    save_csv(args.out/'vong_lap.csv', history)
    save_csv(args.out/'vung_huong.csv', regions)
    save_csv(args.out/'phan_nhanh.csv', splits)
    (args.out/'tong_ket.json').write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf-8')
    if args.plot:
        make_plot(args.out, history, args.epsilon)

    print('=== Algorithm 1: Đĩa tròn đơn vị ===')
    print('F(x1,x2) = x1^2 + x2^2 - 1; p=(0.2,0.3)')
    print(f'epsilon  = {summary["epsilon"]:.6f}')
    print(f'r, R     = {summary["r"]:.9f}, {summary["R"]:.9f}')
    print(f'L        = {summary["L"]:.9f}')
    print('\n  k    N      Lower bound     Upper bound            Gap   Selected rad')
    for row in history:
        if row['k'] in {0,1,2,3,4,5,len(history)-1}:
            print(f'{row["k"]:3d} {row["N"]:4d}  {row["lower"]:15.9f}'
                  f'  {row["upper"]:15.9f}  {row["gap"]:13.9f}'
                  f'  {row["split_radius"]:12.9f}')
    print('\n=== KẾT QUẢ ===')
    print(f'Số lần phân nhánh  : {summary["split_count"]}')
    print(f'Số vùng đang xét   : {summary["active_regions"]}')
    print(f'Tổng số vùng tạo   : {summary["total_regions"]}')
    print(f'Góc hướng trả về   : {summary["theta_deg"]:.9f} độ')
    print(f'W thuật toán       : {summary["W_algorithm"]:.12f}')
    print(f'W giải tích        : {summary["W_exact"]:.12f}')
    print(f'Sai số thực tế     : {summary["actual_error"]:.12f}')
    print(f'Gap chứng nhận     : {summary["gap"]:.12f}')
    print(f'Kiểm tra dừng      : {summary["gap"]:.12f} <= {args.epsilon}: ĐẠT')
    print(f'Đã lưu CSV/JSON tại: {args.out.resolve()}')


if __name__ == '__main__':
    main()

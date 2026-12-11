# realtime_demo.py
import sys
from dataclasses import replace
import numpy as np
import pygame
from scipy.spatial import cKDTree

from config import SimulationConfig
from presets import MATERIAL_PRESETS
from engine import create_species_array, resolve_hard_sphere_collisions
from geometry import pbc_delta_1d, wrap_1d, wrap_positions
import kernels


# =========================================================
# 1. ゲーム向け軽量化設定（粒子数 1,200個・高速処理）
# =========================================================
def build_realtime_config(preset_key: str) -> SimulationConfig:
    base = MATERIAL_PRESETS[preset_key]
    # 粒子数を1200個に減らし、密度が合うように箱サイズを縮小
    scale = (1200.0 / base.n_particles) ** (1.0 / 3.0)
    return replace(
        base,
        n_particles=1200,
        box_size=base.box_size * scale,
        noise_init=0.025,
        noise_final=0.0002,
    )


# =========================================================
# 2. 3D → 2D 投影・回転（カメラ操作用）
# =========================================================
def project_3d_to_2d(
    pos: np.ndarray, box_size: float, yaw: float, pitch: float, screen_w: int, screen_h: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    # 箱の中心を原点 (0, 0, 0) に移動
    centered = pos - (0.5 * box_size)

    # Y軸回転 (Yaw)
    cy, sy = np.cos(yaw), np.sin(yaw)
    x1 = centered[:, 0] * cy - centered[:, 2] * sy
    z1 = centered[:, 0] * sy + centered[:, 2] * cy

    # X軸回転 (Pitch)
    cp, sp = np.cos(pitch), np.sin(pitch)
    y2 = centered[:, 1] * cp - z1 * sp
    z2 = centered[:, 1] * sp + z1 * cp

    # 透視投影（奥行きに応じた拡大縮小）
    cam_dist = box_size * 2.1
    fov = min(screen_w, screen_h) * 1.4
    depth = np.maximum(cam_dist + z2, 0.1)
    factor = fov / depth

    sx = screen_w * 0.5 + x1 * factor
    sy_2d = screen_h * 0.5 - y2 * factor
    return sx, sy_2d, z2


# =========================================================
# 3. メインループ（リアルタイム物理演算＆描画）
# =========================================================
def main():
    pygame.init()
    WIDTH, HEIGHT = 1000, 750
    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    pygame.display.set_caption("Real-Time Kinetic Network Engine (30-60 FPS Demo)")
    clock = pygame.time.Clock()
    font = pygame.font.SysFont("sans", 18)
    font_bold = pygame.font.SysFont("sans", 22, bold=True)

    # 切り替え可能なプリセット一覧
    demo_presets = [
        ("1: Soda-Silicate Glass (脆いガラス)", "SiO2-Na2O (Soda-Silicate Glass)"),
        ("2: DNA Nanostar Gel (柔らかいゲル)", "DNA Nanostar (Soft Matter / Patchy Particle Gel)"),
        ("3: Metal Crystal (液体金属〜結晶)", "Metal Crystal (Single-Element / FCC Close-Packed & High-Rate Rewiring)"),
    ]
    current_preset_idx = 0

    def init_world(preset_key: str):
        cfg = build_realtime_config(preset_key)
        kernels.seed_numba(cfg.seed)
        rng = np.random.default_rng(cfg.seed)
        species = create_species_array(cfg)
        pos = rng.random((cfg.n_particles, 3)) * cfg.box_size
        unwrapped = pos.copy()
        adj_list = np.full((cfg.n_particles, cfg.max_bonds_global), -1, dtype=np.int32)
        degrees = np.zeros(cfg.n_particles, dtype=np.int32)

        # 初期の重なりを軽く解消
        unit_mass = np.ones(cfg.n_particles, dtype=np.float64)
        r_search = float(np.max(cfg.r_excl_table)) * 1.15
        pos, unwrapped = resolve_hard_sphere_collisions(
            pos, unwrapped, species, unit_mass, cfg.r_excl_table, r_search, cfg.box_size, iterations=15
        )
        return cfg, pos, unwrapped, species, adj_list, degrees

    cfg, pos, unwrapped, species, adj_list, degrees = init_world(demo_presets[current_preset_idx][1])

    # リアルタイム操作用の状態変数
    current_temp = 0.0015  # 温度（低いと固体、高いと液体）
    yaw, pitch = 0.5, 0.35
    is_rotating = False
    last_mouse = (0, 0)
    frame_count = 0

    SPECIES_COLORS = [
        (70, 140, 255),   # 青 (Si / Tetramer / Cu)
        (240, 80, 90),    # 赤 (O / Linker)
        (80, 210, 130),   # 緑 (Na / Capper)
        (250, 190, 60),   # 黄
    ]

    running = True
    while running:
        frame_count += 1
        mouse_pos = pygame.mouse.get_pos()
        mouse_buttons = pygame.mouse.get_pressed()

        # --- イベント処理 ---
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_1:
                    current_preset_idx = 0
                    cfg, pos, unwrapped, species, adj_list, degrees = init_world(demo_presets[0][1])
                elif event.key == pygame.K_2:
                    current_preset_idx = 1
                    cfg, pos, unwrapped, species, adj_list, degrees = init_world(demo_presets[1][1])
                elif event.key == pygame.K_3:
                    current_preset_idx = 2
                    cfg, pos, unwrapped, species, adj_list, degrees = init_world(demo_presets[2][1])
                elif event.key == pygame.K_r:
                    cfg, pos, unwrapped, species, adj_list, degrees = init_world(demo_presets[current_preset_idx][1])
                elif event.key == pygame.K_UP:
                    current_temp = min(0.035, current_temp + 0.002)
                elif event.key == pygame.K_DOWN:
                    current_temp = max(0.0001, current_temp - 0.002)
                elif event.key == pygame.K_c:
                    # 瞬間冷却（一気に固める）
                    current_temp = 0.0001
                elif event.key == pygame.K_h:
                    # 瞬間加熱（一気に溶かす）
                    current_temp = 0.025

            elif event.type == pygame.MOUSEBUTTONDOWN:
                if event.button == 3:  # 右ドラッグでカメラ回転
                    is_rotating = True
                    last_mouse = event.pos
            elif event.type == pygame.MOUSEBUTTONUP:
                if event.button == 3:
                    is_rotating = False
            elif event.type == pygame.MOUSEMOTION and is_rotating:
                dx = event.pos[0] - last_mouse[0]
                dy = event.pos[1] - last_mouse[1]
                yaw += dx * 0.008
                pitch = np.clip(pitch + dy * 0.008, -1.4, 1.4)
                last_mouse = event.pos

        # --- 物理ステップ（ゲーム向け軽量化：反復2回・結合更新は2フレームに1回） ---
        eff_mass = 1.0 + cfg.mass_gain_table[species] * degrees
        step_delta = kernels.compute_step_displacement_njit(
            pos, species, adj_list, degrees, eff_mass,
            current_temp, cfg.attraction_beta_table, cfg.box_size
        )
        pos = wrap_positions(pos + step_delta, cfg.box_size)

        # 2D画面投影してマウス位置との距離を計算
        sx, sy_2d, z_depth = project_3d_to_2d(pos, cfg.box_size, yaw, pitch, WIDTH, HEIGHT)

        # 左クリック長押し：マウス周囲に衝撃波＆結合破壊（ハンマー・爆破）
        if mouse_buttons[0]:
            dist_2d = np.hypot(sx - mouse_pos[0], sy_2d - mouse_pos[1])
            hit_mask = dist_2d < 75.0
            hit_indices = np.where(hit_mask)[0]

            for idx in hit_indices:
                # 画面外向きに吹き飛ばす力
                vx = (sx[idx] - mouse_pos[0]) * 0.0015
                vy = -(sy_2d[idx] - mouse_pos[1]) * 0.0015
                pos[idx, 0] = wrap_1d(pos[idx, 0] + vx, cfg.box_size)
                pos[idx, 1] = wrap_1d(pos[idx, 1] + vy, cfg.box_size)

                # 当たった粒子の結合を強制切断（破壊！）
                while degrees[idx] > 0:
                    nbr = adj_list[idx, 0]
                    kernels.remove_bond(adj_list, degrees, idx, nbr)

        # 衝突解決（ゲーム用に iterations=2 に軽量化）
        r_search = max(float(np.max(cfg.r_excl_table)) * 1.15, float(np.max(cfg.r_bind_table)))
        pos, unwrapped = resolve_hard_sphere_collisions(
            pos, unwrapped, species, eff_mass, cfg.r_excl_table, r_search, cfg.box_size, iterations=2
        )

        # 結合の切断と再結合（2フレームに1回に間引いて高速化）
        if frame_count % 2 == 0:
            thermal_ratio = max(current_temp / cfg.noise_init, 0.05)
            kernels.break_bonds_njit(
                pos, species, adj_list, degrees,
                cfg.r_break_table, cfg.p_break_table, thermal_ratio, cfg.box_size
            )
            tree = cKDTree(pos, boxsize=cfg.box_size)
            near_pairs = tree.query_pairs(r=r_search, output_type="ndarray")
            kernels.form_bonds_njit(
                pos, species, adj_list, degrees, near_pairs,
                cfg.max_bonds_table, cfg.r_bind_table, cfg.p_bind_table, cfg.box_size
            )

        # --- 描画処理 ---
        screen.fill((18, 22, 30))

        # 奥から手前へソート（Zソート）
        order = np.argsort(-z_depth)

        # 1. 結合線（ネットワーク）の描画
        max_draw_dist = cfg.box_size * 0.35
        for i in order:
            deg = degrees[i]
            if deg == 0:
                continue
            p_i = pos[i]
            x1, y1 = int(sx[i]), int(sy_2d[i])
            for k in range(deg):
                j = adj_list[i, k]
                if i < j:
                    # 周期境界をまたぐ長い線は描かない
                    if np.linalg.norm(p_i - pos[j]) < max_draw_dist:
                        x2, y2 = int(sx[j]), int(sy_2d[j])
                        pygame.draw.line(screen, (90, 110, 140), (x1, y1), (x2, y2), 1)

        # 2. 粒子の描画
        for i in order:
            col = SPECIES_COLORS[species[i] % len(SPECIES_COLORS)]
            radius = max(2, int(5.5 - z_depth[i] * 1.5))
            pygame.draw.circle(screen, col, (int(sx[i]), int(sy_2d[i])), radius)

        # マウスカーソル（破壊エリアの可視化）
        cursor_color = (255, 80, 80) if mouse_buttons[0] else (120, 140, 170)
        pygame.draw.circle(screen, cursor_color, mouse_pos, 75, 2 if mouse_buttons[0] else 1)

        # --- UIテキスト（操作説明＆FPS表示） ---
        fps = clock.get_fps()
        total_bonds = int(np.sum(degrees)) // 2
        state_str = "SOLID (固体)" if current_temp < 0.003 else ("GEL/SOFT (軟化)" if current_temp < 0.012 else "LIQUID (液体)")

        ui_lines = [
            f"FPS: {fps:.1f}  |  Particles: {cfg.n_particles}  |  Active Bonds: {total_bonds}",
            f"Material: {demo_presets[current_preset_idx][0]}",
            f"Temp (Noise): {current_temp:.4f} [{state_str}]",
        "",
        "[Controls]",
        "Left Click (Hold) : Smash & Break Bonds (破壊)",
        "Right Drag        : Rotate 3D Camera (視点回転)",
        "[1] [2] [3]       : Switch Material (ガラス / ゲル / 金属)",
        "[H] Heat (溶かす) / [C] Cool (急冷・固化) / [UP/DOWN] Temp",
        "[R] Reset World",
    ]
    for idx, line in enumerate(ui_lines):
        surf = (font_bold if idx == 0 else font).render(line, True, (230, 235, 245))
        screen.blit(surf, (16, 14 + idx * 24))
    pygame.display.flip()
    clock.tick(60)
pygame.quit()
sys.exit()


if __name__ == "__main__":
    main()
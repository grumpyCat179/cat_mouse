# the_feint/ui/viewer.py
from __future__ import annotations
import os
import pygame
import torch
import numpy as np
from .. import config
from ..engine.agent_registry import AgentsRegistry, COL_X, COL_Y, COL_TEAM_ID, COL_ENERGY, COL_SCORE, COL_IS_ALIVE, TEAM_RUNNER, TEAM_HUNTER
from ..engine.tick import TickEngine
from ..engine import grid as grid_engine
# --- Constants & Configuration ---
# ... (rest of the file is mostly the same)
FONT_NAME = "consolas"
COLORS = {
    "bg": (20, 22, 28),
    "grid_lines": (40, 42, 48),
    "wall": (110, 110, 120),
    "source": (155, 89, 182),
    "runner": (46, 204, 113),
    "hunter": (231, 76, 60),
    "text": (230, 230, 230),
    "text_dim": (180, 186, 194),
    "hud_bg": (12, 14, 18),
    "side_bg": (18, 20, 26),
    "bar_bg": (38, 42, 48),
    "pause_text": (241, 196, 15)
}


class Camera:
    # ... (Camera class is unchanged)
    def __init__(self, cell_size: int, world_w: int, world_h: int):
        self.cell_size = float(cell_size)
        self.zoom = 1.0
        self.offset_x = 0.0
        self.offset_y = 0.0
        self.world_w = world_w
        self.world_h = world_h
    @property
    def render_cell_size(self) -> int: return int(self.cell_size * self.zoom)
    def pan(self, dx: float, dy: float): self.offset_x -= dx; self.offset_y -= dy
    def zoom_at(self, factor: float, mouse_pos: tuple[int, int], world_rect: pygame.Rect):
        world_x_before, world_y_before = self.screen_to_world(mouse_pos, world_rect)
        self.zoom = max(0.25, min(8.0, self.zoom * factor))
        world_x_after, world_y_after = self.screen_to_world(mouse_pos, world_rect)
        self.offset_x += world_x_before - world_x_after
        self.offset_y += world_y_before - world_y_after
    def world_to_screen(self, x: float, y: float) -> tuple[int, int]:
        screen_x = int((x - self.offset_x) * self.render_cell_size)
        screen_y = int((y - self.offset_y) * self.render_cell_size)
        return screen_x, screen_y
    def screen_to_world(self, screen_pos: tuple[int, int], world_rect: pygame.Rect) -> tuple[float, float]:
        px, py = screen_pos
        world_x = (px - world_rect.x) / self.render_cell_size + self.offset_x
        world_y = (py - world_rect.y) / self.render_cell_size + self.offset_y
        return world_x, world_y


class TextCache:
    # ... (TextCache class is unchanged)
    def __init__(self):
        self.fonts = { 13: pygame.font.SysFont(FONT_NAME, 13), 16: pygame.font.SysFont(FONT_NAME, 16), 18: pygame.font.SysFont(FONT_NAME, 18) }
        self.cache = {}
    def render(self, text, size, color):
        key = (text, size, color)
        if key not in self.cache: self.cache[key] = self.fonts[size].render(text, True, color)
        return self.cache[key]


class Viewer:
    def __init__(self, grid: torch.Tensor, registry: AgentsRegistry, engine: TickEngine):
        # ... (__init__ is unchanged)
        os.environ.setdefault("SDL_VIDEO_CENTERED", "1")
        pygame.init()
        pygame.display.set_caption("The Feint - Emergent Tactics Simulation")
        self.grid = grid
        self.registry = registry
        self.engine = engine
        self.paused = False
        self.speed_multiplier = 1.0
        self.selected_agent_slot = None
        self.W, self.H = config.GRID_WIDTH, config.GRID_HEIGHT
        self.W_pix, self.H_pix = 1280, 800
        self.screen = pygame.display.set_mode((self.W_pix, self.H_pix), pygame.RESIZABLE)
        self.clock = pygame.time.Clock()
        self.text_cache = TextCache()
        self.cam = Camera(config.CELL_SIZE, self.W, self.H)

    def run(self):
        # ... (run loop is unchanged)
        running = True
        frame_count = 0
        while running:
            for event in pygame.event.get():
                if event.type == pygame.QUIT: running = False
                elif event.type == pygame.VIDEORESIZE:
                    self.W_pix, self.H_pix = event.w, event.h
                    self.screen = pygame.display.set_mode((self.W_pix, self.H_pix), pygame.RESIZABLE)
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_SPACE: self.paused = not self.paused
                    elif event.key == pygame.K_ESCAPE: running = False
                    elif event.key in [pygame.K_EQUALS, pygame.K_PLUS]: self.speed_multiplier = min(16, self.speed_multiplier * 2)
                    elif event.key == pygame.K_MINUS: self.speed_multiplier = max(0.25, self.speed_multiplier / 2)
                elif event.type == pygame.MOUSEBUTTONDOWN:
                    if self.world_rect.collidepoint(event.pos):
                        if event.button == 1:
                            wx, wy = self.cam.screen_to_world(event.pos, self.world_rect)
                            self._select_agent_at(int(wx), int(wy))
                        elif event.button == 4: self.cam.zoom_at(1.1, event.pos, self.world_rect)
                        elif event.button == 5: self.cam.zoom_at(1/1.1, event.pos, self.world_rect)
            keys = pygame.key.get_pressed()
            pan_speed = 5.0 / self.cam.zoom
            if keys[pygame.K_a] or keys[pygame.K_LEFT]: self.cam.pan(pan_speed, 0)
            if keys[pygame.K_d] or keys[pygame.K_RIGHT]: self.cam.pan(-pan_speed, 0)
            if keys[pygame.K_w] or keys[pygame.K_UP]: self.cam.pan(0, pan_speed)
            if keys[pygame.K_s] or keys[pygame.K_DOWN]: self.cam.pan(0, -pan_speed)
            num_ticks = 0
            if not self.paused:
                if self.speed_multiplier >= 1: num_ticks = int(self.speed_multiplier)
                elif frame_count % int(1 / self.speed_multiplier) == 0: num_ticks = 1
            for _ in range(num_ticks): self.engine.run_tick()
            self.draw()
            pygame.display.flip()
            self.clock.tick(config.TARGET_FPS)
            frame_count += 1
        pygame.quit()

    def _select_agent_at(self, world_x: int, world_y: int):
        # ... (_select_agent_at is unchanged)
        self.selected_agent_slot = None
        alive_indices = self.registry.get_alive_indices()
        if alive_indices.numel() == 0: return
        positions = self.registry.get_positions(alive_indices)
        match = (positions[:, 0] == world_x) & (positions[:, 1] == world_y)
        if match.any():
            self.selected_agent_slot = alive_indices[match.nonzero(as_tuple=False)[0]].item()

    def draw(self):
        # ... (draw is unchanged)
        self.screen.fill(COLORS["bg"])
        self._calculate_layout()
        self._draw_world()
        self._draw_hud()
        self._draw_side_panel()

    def _calculate_layout(self):
        # ... (_calculate_layout is unchanged)
        side_width = max(280, min(400, int(self.W_pix * 0.25)))
        hud_height = 100 # Increased height for scores
        margin = 8
        self.world_rect = pygame.Rect(margin, margin, self.W_pix - side_width - 3 * margin, self.H_pix - hud_height - 2 * margin)
        self.hud_rect = pygame.Rect(0, self.H_pix - hud_height, self.W_pix, hud_height)
        self.side_rect = pygame.Rect(self.world_rect.right + margin, margin, side_width, self.world_rect.height)

    def _draw_world(self):
        # ... (_draw_world is unchanged)
        world_surface = self.screen.subsurface(self.world_rect)
        world_surface.fill(COLORS["bg"])
        cs = self.cam.render_cell_size
        if cs <= 0: return
        x_start, y_start = self.cam.screen_to_world((0,0), pygame.Rect(0,0,0,0))
        x_end, y_end = self.cam.screen_to_world((self.world_rect.width, self.world_rect.height), pygame.Rect(0,0,0,0))
        grid_np = self.grid.cpu().numpy()
        for y in range(max(0, int(y_start)), min(self.H, int(y_end) + 1)):
            for x in range(max(0, int(x_start)), min(self.W, int(x_end) + 1)):
                sx, sy = self.cam.world_to_screen(x, y)
                rect = (sx, sy, cs, cs)
                if grid_np[grid_engine.CHANNEL_WALLS, y, x] == 1.0: pygame.draw.rect(world_surface, COLORS["wall"], rect)
                elif grid_np[grid_engine.CHANNEL_SOURCE, y, x] == 1.0: pygame.draw.rect(world_surface, COLORS["source"], rect)
                elif cs > 4: pygame.draw.rect(world_surface, COLORS["grid_lines"], rect, 1)
        agent_data = self.registry.agent_data.cpu()
        for i in self.registry.get_alive_indices().cpu().tolist():
            ax, ay = agent_data[i, COL_X].item(), agent_data[i, COL_Y].item()
            sx, sy = self.cam.world_to_screen(ax, ay)
            if self.world_rect.collidepoint(sx + self.world_rect.x, sy + self.world_rect.y):
                color = COLORS["runner"] if agent_data[i, COL_TEAM_ID] == TEAM_RUNNER else COLORS["hunter"]
                rect = pygame.Rect(sx, sy, cs, cs)
                pygame.draw.rect(world_surface, color, rect)
                if cs > 8:
                    energy_ratio = agent_data[i, COL_ENERGY].item() / config.MAX_ENERGY
                    bar_h = max(1, cs // 8)
                    bar_y = sy - bar_h - 2
                    pygame.draw.rect(world_surface, COLORS["bar_bg"], (sx, bar_y, cs, bar_h))
                    pygame.draw.rect(world_surface, color, (sx, bar_y, cs * energy_ratio, bar_h))
        if self.selected_agent_slot is not None:
            data = agent_data[self.selected_agent_slot]
            if data[COL_IS_ALIVE] > 0.5:
                ax, ay = data[COL_X].item(), data[COL_Y].item()
                sx, sy = self.cam.world_to_screen(ax, ay)
                pygame.draw.rect(world_surface, COLORS["pause_text"], (sx, sy, cs, cs), 2)

    def _draw_hud(self):
        # --- MODIFIED: This function is updated to show scores ---
        self.screen.fill(COLORS["hud_bg"], self.hud_rect)
        y, x = self.hud_rect.y + 10, 15
        
        status = f"[PAUSED]" if self.paused else f"[{self.speed_multiplier}x SPEED]"
        tick_surf = self.text_cache.render(f"Tick: {self.engine.tick_count} {status}", 16, COLORS["pause_text"] if self.paused else COLORS["text"])
        self.screen.blit(tick_surf, (x, y))

        agent_data = self.registry.agent_data.cpu()
        runner_energy = "Dead"
        hunter_energy = "Dead"
        
        # We know runner is slot 0 and hunter is slot 1
        runner_score = f"{agent_data[0, COL_SCORE].item():.1f}"
        hunter_score = f"{agent_data[1, COL_SCORE].item():.1f}"
        
        if agent_data[0, COL_IS_ALIVE] > 0.5: runner_energy = f"{agent_data[0, COL_ENERGY].item():.1f}"
        if agent_data[1, COL_IS_ALIVE] > 0.5: hunter_energy = f"{agent_data[1, COL_ENERGY].item():.1f}"

        runner_score_surf = self.text_cache.render(f"Runner Score: {runner_score}", 16, COLORS["runner"])
        hunter_score_surf = self.text_cache.render(f"Hunter Score: {hunter_score}", 16, COLORS["hunter"])
        self.screen.blit(runner_score_surf, (x, y + 25))
        self.screen.blit(hunter_score_surf, (x, y + 45))
        
        runner_energy_surf = self.text_cache.render(f"Energy: {runner_energy}", 13, COLORS["text_dim"])
        hunter_energy_surf = self.text_cache.render(f"Energy: {hunter_energy}", 13, COLORS["text_dim"])
        self.screen.blit(runner_energy_surf, (x + 250, y + 28))
        self.screen.blit(hunter_energy_surf, (x + 250, y + 48))
    
    def _draw_side_panel(self):
        # ... (_draw_side_panel is unchanged)
        self.screen.fill(COLORS["side_bg"], self.side_rect)
        y, x = self.side_rect.y + 15, self.side_rect.x + 15
        title = self.text_cache.render("Agent Inspector", 18, COLORS["text"])
        self.screen.blit(title, (x, y)); y += 30
        if self.selected_agent_slot is None:
            info = self.text_cache.render("Click an agent to inspect.", 13, COLORS["text_dim"])
            self.screen.blit(info, (x, y))
            return
        data = self.registry.agent_data[self.selected_agent_slot].cpu()
        if data[COL_IS_ALIVE] < 0.5:
            info = self.text_cache.render("Agent is dead.", 13, COLORS["hunter"])
            self.screen.blit(info, (x, y))
            return
        team_name = "Runner" if data[COL_TEAM_ID] == TEAM_RUNNER else "Hunter"
        team_color = COLORS["runner"] if team_name == "Runner" else COLORS["hunter"]
        self.screen.blit(self.text_cache.render(f"Type: {team_name}", 16, team_color), (x, y)); y += 22
        self.screen.blit(self.text_cache.render(f"Slot: {self.selected_agent_slot}", 13, COLORS["text_dim"]), (x, y)); y += 18
        self.screen.blit(self.text_cache.render(f"Position: ({int(data[COL_X])}, {int(data[COL_Y])})", 13, COLORS["text_dim"]), (x, y)); y += 18
        self.screen.blit(self.text_cache.render(f"Energy: {data[COL_ENERGY]:.2f} / {config.MAX_ENERGY}", 13, COLORS["text_dim"]), (x, y)); y += 18
        self.screen.blit(self.text_cache.render(f"Score: {data[COL_SCORE]:.2f}", 13, COLORS["text_dim"]), (x, y)); y += 30
        brain = self.registry.brains[self.selected_agent_slot]
        if brain:
            params = sum(p.numel() for p in brain.parameters() if p.requires_grad)
            self.screen.blit(self.text_cache.render("Brain: Transformer", 13, COLORS["text_dim"]), (x, y)); y += 18
            self.screen.blit(self.text_cache.render(f"  - Embed Dim: {brain.embed_dim}", 13, COLORS["text_dim"]), (x, y)); y += 18
            self.screen.blit(self.text_cache.render(f"  - Parameters: {params:,}", 13, COLORS["text_dim"]), (x, y)); y += 18
# src/game.py
import pygame
import random
import numpy as np
import collections

Point = collections.namedtuple('Point', 'x, y')

class Direction:
    RIGHT = 0
    LEFT = 1
    UP = 2
    DOWN = 3


class SnakeGame:
    def __init__(self, grid_size=20, block_size=15, render_mode=False, max_steps=1000):
        self.grid_size = grid_size
        self.block_size = block_size
        self.render_mode = render_mode  # ✅ renamed to avoid conflicts
        self.w = grid_size * block_size
        self.h = grid_size * block_size
        self.max_steps = max_steps
        self.window = None
        self.clock = None
        self.reset()

    # -------------------- Core --------------------
    def reset(self):
        self.direction = Direction.RIGHT
        self.head = Point(self.grid_size // 2, self.grid_size // 2)
        self.snake = [
            self.head,
            Point(self.head.x - 1, self.head.y),
            Point(self.head.x - 2, self.head.y)
        ]
        self.score = 0
        self.frame_iteration = 0
        self._place_food()
        return self._get_state()

    def _place_food(self):
        while True:
            x = random.randint(0, self.grid_size - 1)
            y = random.randint(0, self.grid_size - 1)
            food = Point(x, y)
            if food not in self.snake:
                self.food = food
                break

    def _is_collision(self, pt=None):
        if pt is None:
            pt = self.head
        if pt.x < 0 or pt.x >= self.grid_size or pt.y < 0 or pt.y >= self.grid_size:
            return True
        if pt in self.snake[1:]:
            return True
        return False

    def step(self, action):
        self.frame_iteration += 1
        self._move(action)
        self.snake.insert(0, self.head)

        reward, done = 0, False
        if self._is_collision():
            done, reward = True, -10
            return self._get_state(), reward, done, self.score

        if self.head == self.food:
            self.score += 1
            reward = 10
            self._place_food()
        else:
            self.snake.pop()

        if self.frame_iteration > self.max_steps:
            done = True

        if self.render_mode:
            self._render()
            self.clock.tick(15)

        return self._get_state(), reward, done, self.score

    # -------------------- Movement --------------------
    def _move(self, action):
        clock_wise = [Direction.RIGHT, Direction.DOWN, Direction.LEFT, Direction.UP]
        idx = clock_wise.index(self.direction)

        if action == 0:   # straight
            new_dir = clock_wise[idx]
        elif action == 1:  # right
            new_dir = clock_wise[(idx + 1) % 4]
        else:              # left
            new_dir = clock_wise[(idx - 1) % 4]

        self.direction = new_dir

        x, y = self.head.x, self.head.y
        if self.direction == Direction.RIGHT:
            x += 1
        elif self.direction == Direction.LEFT:
            x -= 1
        elif self.direction == Direction.UP:
            y -= 1
        elif self.direction == Direction.DOWN:
            y += 1
        self.head = Point(x, y)

    # -------------------- State --------------------
    def _get_state(self):
        head = self.head
        point_l = Point(head.x - 1, head.y)
        point_r = Point(head.x + 1, head.y)
        point_u = Point(head.x, head.y - 1)
        point_d = Point(head.x, head.y + 1)

        dir_l = self.direction == Direction.LEFT
        dir_r = self.direction == Direction.RIGHT
        dir_u = self.direction == Direction.UP
        dir_d = self.direction == Direction.DOWN

        state = [
            # Danger straight
            (dir_r and self._is_collision(point_r)) or
            (dir_l and self._is_collision(point_l)) or
            (dir_u and self._is_collision(point_u)) or
            (dir_d and self._is_collision(point_d)),

            # Danger right
            (dir_u and self._is_collision(point_r)) or
            (dir_d and self._is_collision(point_l)) or
            (dir_l and self._is_collision(point_u)) or
            (dir_r and self._is_collision(point_d)),

            # Danger left
            (dir_d and self._is_collision(point_r)) or
            (dir_u and self._is_collision(point_l)) or
            (dir_r and self._is_collision(point_u)) or
            (dir_l and self._is_collision(point_d)),

            dir_l, dir_r, dir_u, dir_d,
            self.food.x < head.x,
            self.food.x > head.x,
            self.food.y < head.y,
            self.food.y > head.y
        ]
        return np.array(state, dtype=int)

    # -------------------- Rendering --------------------
    def _render(self):
        if not self.window:
            pygame.init()
            self.window = pygame.display.set_mode((self.w, self.h))
            pygame.display.set_caption('AI Snake 🐍')
            self.clock = pygame.time.Clock()

        self.window.fill((25, 25, 25))
        for i, pt in enumerate(self.snake):
            color = (0, 255, 100) if i == 0 else (50, 205, 50)
            pygame.draw.rect(
                self.window,
                color,
                pygame.Rect(pt.x * self.block_size, pt.y * self.block_size,
                            self.block_size - 1, self.block_size - 1)
            )

        pygame.draw.circle(
            self.window,
            (255, 70, 70),
            (self.food.x * self.block_size + self.block_size // 2,
             self.food.y * self.block_size + self.block_size // 2),
            self.block_size // 2 - 2
        )
        pygame.display.flip()

        def _render(self):
           if not self.window:
            pygame.init()
            self.window = pygame.display.set_mode((self.w, self.h))
            pygame.display.set_caption('AI Snake 🐍')
            self.clock = pygame.time.Clock()

        self.window.fill((25, 25, 25))
        for i, pt in enumerate(self.snake):
            color = (0, 255, 100) if i == 0 else (50, 205, 50)
            pygame.draw.rect(
                self.window,
                color,
                pygame.Rect(pt.x * self.block_size, pt.y * self.block_size,
                            self.block_size - 1, self.block_size - 1)
            )

        pygame.draw.circle(
            self.window,
            (255, 70, 70),
            (self.food.x * self.block_size + self.block_size // 2,
             self.food.y * self.block_size + self.block_size // 2),
            self.block_size // 2 - 2
        )
        pygame.display.flip()

    # -------------------- Public Render Wrapper --------------------
    def render(self):
        """Public render function for external visualization (e.g., in test.py)"""
        if self.render_mode:
            self._render()

    def close(self):
        if self.render_mode:
            pygame.quit()



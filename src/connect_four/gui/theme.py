BACKGROUND = (22, 18, 54)
BACKGROUND_TOP = (40, 24, 92)
PANEL = (36, 31, 88)
PANEL_BORDER = (99, 84, 214)
BOARD = (67, 56, 202)
BOARD_SHADOW = (38, 30, 120)
HOLE = (20, 16, 50)
PLAYER_ONE = (192, 132, 252)
PLAYER_ONE_DARK = (147, 51, 234)
PLAYER_TWO = (56, 189, 248)
PLAYER_TWO_DARK = (37, 99, 235)
TEXT = (233, 229, 255)
MUTED = (165, 160, 220)
ACCENT = (244, 114, 182)
GOOD = (52, 211, 153)
BAD = (248, 113, 113)
HIGHLIGHT = (250, 204, 21)
BUTTON = (76, 64, 180)
BUTTON_HOVER = (109, 91, 230)
BUTTON_ACTIVE = (168, 85, 247)

PLAYER_COLORS = {1: (PLAYER_ONE, PLAYER_ONE_DARK), 2: (PLAYER_TWO, PLAYER_TWO_DARK)}

WIDTH = 1200
HEIGHT = 780
CELL = 78
BOARD_X = 70
BOARD_Y = 130
PANEL_X = 660


def blend(a: tuple[int, int, int], b: tuple[int, int, int], t: float) -> tuple[int, int, int]:
    t = max(0.0, min(1.0, t))
    return (
        int(a[0] + (b[0] - a[0]) * t),
        int(a[1] + (b[1] - a[1]) * t),
        int(a[2] + (b[2] - a[2]) * t),
    )


def value_color(value: float) -> tuple[int, int, int]:
    if value >= 0:
        return blend((140, 140, 170), GOOD, value)
    return blend((140, 140, 170), BAD, -value)

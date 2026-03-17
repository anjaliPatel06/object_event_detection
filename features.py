import numpy as np
import math

def get_center(box):
    x1, y1, x2, y2 = box
    return ((x1 + x2) // 2, (y1 + y2) // 2)


def compute_features(track):
    features = []

    for i in range(1, len(track)):
        x1, y1 = track[i-1]
        x2, y2 = track[i]

        dx = x2 - x1
        dy = y2 - y1

        speed = math.sqrt(dx**2 + dy**2)

        # acceleration
        if i > 1:
            px1, py1 = track[i-2]
            prev_speed = math.sqrt((x1 - px1)**2 + (y1 - py1)**2)
            acc = speed - prev_speed
        else:
            acc = 0

        # direction angle
        angle = math.atan2(dy, dx)

        # sudden direction change (IMPORTANT)
        if i > 1:
            prev_dx = track[i-1][0] - track[i-2][0]
            prev_dy = track[i-1][1] - track[i-2][1]
            prev_angle = math.atan2(prev_dy, prev_dx)
            angle_change = abs(angle - prev_angle)
        else:
            angle_change = 0

        # sudden stop indicator (IMPORTANT)
        stop_flag = 1 if speed < 2 else 0

        features.append([
            dx,
            dy,
            speed,
            acc,
            angle,
            angle_change,
            stop_flag
        ])

    return np.array(features)
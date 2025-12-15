from typing import List

def bresenham_line_3d(point1: List, point2: List):

    z1, y1, x1 = point1
    z2, y2, x2 = point2
    line_voxels = []
    line_voxels.append(point1)
    dif_vec = [abs(c2-c1) for c2, c1 in zip(point2, point1)]
    zs, ys, xs = [1 if c2>c1 else -1 for c2, c1 in zip(point2, point1)]
    dz, dy, dx = dif_vec

    # Driving axis is X-axis"
    if (dx >= dy and dx >= dz):        
        p1 = 2 * dy - dx
        p2 = 2 * dz - dx
        while (x1 != x2):
            x1 += xs
            if (p1 >= 0):
                y1 += ys
                p1 -= 2 * dx
            if (p2 >= 0):
                z1 += zs
                p2 -= 2 * dx
            p1 += 2 * dy
            p2 += 2 * dz
            line_voxels.append([z1, y1, x1])

    # Driving axis is Y-axis"
    elif (dy >= dx and dy >= dz):       
        p1 = 2 * dx - dy
        p2 = 2 * dz - dy
        while (y1 != y2):
            y1 += ys
            if (p1 >= 0):
                x1 += xs
                p1 -= 2 * dy
            if (p2 >= 0):
                z1 += zs
                p2 -= 2 * dy
            p1 += 2 * dx
            p2 += 2 * dz
            line_voxels.append([z1, y1, x1])

    # Driving axis is Z-axis"
    else:        
        p1 = 2 * dy - dz
        p2 = 2 * dx - dz
        while (z1 != z2):
            z1 += zs
            if (p1 >= 0):
                y1 += ys
                p1 -= 2 * dz
            if (p2 >= 0):
                x1 += xs
                p2 -= 2 * dz
            p1 += 2 * dy
            p2 += 2 * dx
            line_voxels.append([z1, y1, x1])

    return line_voxels
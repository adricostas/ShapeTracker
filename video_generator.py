import cv2
import numpy as np
import random
import math

def create_synthetic_video(output_path="sample_video.mp4", duration_sec=30, fps=30):
    """
    Generates a dynamic synthetic video with circles and squares.
    Includes collision detection during spawn to ensure new objects 
    are not occluded by existing ones when they appear.
    Adjusted with ultra-short blinks to match low confirmation thresholds.
    """
    width, height = 1280, 720
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    total_frames = duration_sec * fps
    objects = []
    
    # Population settings
    TARGET_OBJECTS = 5 

    def get_distance(p1, p2):
        return math.sqrt((p1[0] - p2[0])**2 + (p1[1] - p2[1])**2)

    def create_shape(existing_objects, force_inside=True):
        size = random.randint(100, 160)
        
        # Collision-aware spawn logic
        pos = [0.0, 0.0]
        max_attempts = 100 
        found_spot = False

        for _ in range(max_attempts):
            if force_inside:
                temp_pos = [
                    float(random.randint(size, width - size)),
                    float(random.randint(size, height - size))
                ]
            else:
                edge = random.choice(['top', 'bottom', 'left', 'right'])
                if edge == 'left': temp_pos = [-size, random.randint(size, height - size)]
                elif edge == 'right': temp_pos = [width + size, random.randint(size, height - size)]
                elif edge == 'top': temp_pos = [random.randint(size, width - size), -size]
                else: temp_pos = [random.randint(size, width - size), height + size]
            
            is_occluded = False
            for obj in existing_objects:
                safe_distance = (size / 2 + obj["size"] / 2) + 60
                if get_distance(temp_pos, obj["pos"]) < safe_distance:
                    is_occluded = True
                    break
            
            if not is_occluded:
                pos = temp_pos
                found_spot = True
                break
        
        if not found_spot:
            return None

        if force_inside:
            angle = random.uniform(0, 2 * math.pi)
        else:
            if temp_pos[0] < 0: angle = random.uniform(-math.pi/4, math.pi/4)
            elif temp_pos[0] > width: angle = random.uniform(3*math.pi/4, 5*math.pi/4)
            elif temp_pos[1] < 0: angle = random.uniform(math.pi/4, 3*math.pi/4)
            else: angle = random.uniform(-3*math.pi/4, -math.pi/4)

        speed = random.uniform(1.8, 3.2)
        vel = [math.cos(angle) * speed, math.sin(angle) * speed]

        return {
            "id": random.randint(1000, 9999),
            "type": random.choice(["circle", "square"]),
            "color": (random.randint(60, 255), random.randint(60, 255), random.randint(60, 255)),
            "pos": pos,
            "vel": vel,
            "size": size,
            "visible": True,
            "blink_timer": 0,
            "frames_since_blink": 0
        }

    while len(objects) < TARGET_OBJECTS:
        new_obj = create_shape(objects, force_inside=True)
        if new_obj:
            objects.append(new_obj)

    for frame_idx in range(total_frames):
        frame = np.zeros((height, width, 3), dtype=np.uint8)

        if len(objects) < TARGET_OBJECTS:
            spawn_inside = random.random() < 0.85
            new_obj = create_shape(objects, force_inside=spawn_inside)
            if new_obj:
                objects.append(new_obj)

        active_objects = []
        for obj in objects:
            obj["pos"][0] += obj["vel"][0]
            obj["pos"][1] += obj["vel"][1]

            # Blink logic ultra-short (1 to 4 frames)
            obj["frames_since_blink"] += 1
            if obj["blink_timer"] > 0:
                obj["blink_timer"] -= 1
                obj["visible"] = False
                if obj["blink_timer"] == 0:
                    obj["visible"] = True
                    obj["frames_since_blink"] = 0
            # Desapariciones muy breves para no romper el umbral del tracker
            elif obj["frames_since_blink"] > 150 and random.random() < 0.005:
                obj["blink_timer"] = random.randint(1, 4)

            if obj["visible"]:
                x, y = int(obj["pos"][0]), int(obj["pos"][1])
                s = obj["size"]
                if obj["type"] == "circle":
                    cv2.circle(frame, (x, y), s // 2, obj["color"], -1)
                else:
                    cv2.rectangle(frame, (x - s//2, y - s//2), (x + s//2, y + s//2), obj["color"], -1)

            margin = 250
            is_out = (obj["pos"][0] < -margin or obj["pos"][0] > width + margin or 
                      obj["pos"][1] < -margin or obj["pos"][1] > height + margin)
            
            if not is_out:
                active_objects.append(obj)
        
        objects = active_objects

        noise = np.random.randint(0, 3, (height, width, 3), dtype='uint8')
        frame = cv2.add(frame, noise)
        out.write(frame)

    out.release()
    print(f"Synthetic video successfully generated at: {output_path}")

if __name__ == "__main__":
    create_synthetic_video()
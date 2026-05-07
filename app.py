import cv2
import mediapipe as mp
import numpy as np
from PIL import Image
import torch
from transformers import AutoImageProcessor, SiglipForImageClassification
from collections import deque

model_name = "prithivMLmods/Alphabet-Sign-Language-Detection"
model = SiglipForImageClassification.from_pretrained(model_name)
processor = AutoImageProcessor.from_pretrained(model_name)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)
model.eval()

# --- MediaPipe Hands Setup ---
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

# --- Prediction buffer for smoothing ---
pred_buffer = deque(maxlen=5)

# --- Realistic CNN Animation Class ---
class RealisticCNNAnimation:
    def __init__(self, frame_shape):
        self.h, self.w = frame_shape[:2]
        self.start_x = self.w - 360
        self.start_y = self.h - 220

        # Define layers with node counts (Input, Conv, Pool, FC, Output)
        self.layers = [5, 8, 6, 4, 2]
        self.layer_positions = []
        self.node_radius = 12

        max_nodes = max(self.layers)
        layer_spacing_x = 70
        for i, nodes_count in enumerate(self.layers):
            x = self.start_x + i * layer_spacing_x
            # Center nodes vertically in available height
            total_height = (nodes_count - 1) * 3 * self.node_radius
            y_start = self.start_y + (max_nodes * 3 * self.node_radius - total_height) // 2
            positions = [(x, int(y_start + j * 3 * self.node_radius)) for j in range(nodes_count)]
            self.layer_positions.append(positions)

        # Pulses parameters
        self.pulse_speed = 3  # pixels per frame
        self.pulse_spacing = 25  # pixels between pulses
        self.pulses_per_line = 4

        # Each pulse on each edge: store progress [0..1]
        # Initialize all pulses at different offsets for continuous flow
        self.pulses = []
        for i in range(len(self.layer_positions) - 1):
            layer_pulses = []
            for start_node in self.layer_positions[i]:
                node_pulses = []
                for end_node in self.layer_positions[i + 1]:
                    # Each connection has pulses with different initial offsets (0 to 1)
                    node_pulses.append([j / self.pulses_per_line for j in range(self.pulses_per_line)])
                layer_pulses.append(node_pulses)
            self.pulses.append(layer_pulses)

    def draw(self, frame):
        # Draw nodes
        for positions in self.layer_positions:
            for (x, y) in positions:
                cv2.circle(frame, (x, y), self.node_radius, (100, 160, 255), 3)
                cv2.circle(frame, (x, y), self.node_radius - 6, (50, 110, 200), -1)

        # Draw connections and pulses flowing
        for layer_idx in range(len(self.layer_positions) - 1):
            for i, start_node in enumerate(self.layer_positions[layer_idx]):
                for j, end_node in enumerate(self.layer_positions[layer_idx + 1]):
                    # Draw faint base connection line
                    cv2.line(frame, start_node, end_node, (100, 160, 255), 1)

                    # Animate pulses on this connection
                    pulse_positions = self.pulses[layer_idx][i][j]
                    for k, prog in enumerate(pulse_positions):
                        # Progress along line (0 to 1)
                        prog = (prog + self.pulse_speed / 100) % 1.0
                        self.pulses[layer_idx][i][j][k] = prog

                        # Calculate pulse position
                        start = np.array(start_node)
                        end = np.array(end_node)
                        point = start + (end - start) * prog
                        point = tuple(point.astype(int))

                        # Draw glowing pulse (circle with fading alpha effect)
                        radius = 6
                        intensity = int(255 * (1 - abs(prog - 0.5) * 2))  # Pulse brightest in middle

                        # Glow effect by drawing multiple transparent circles
                        self._draw_glowing_circle(frame, point, radius, (0, 255, 255, intensity))

    def _draw_glowing_circle(self, frame, center, radius, color_with_alpha):
        # OpenCV does not support alpha directly; approximate with layered circles

        # Extract color and alpha
        b, g, r, a = color_with_alpha
        overlay = frame.copy()

        # Draw circle on overlay with full color
        cv2.circle(overlay, center, radius, (b, g, r), -1)

        # Blend overlay with original using alpha (a/255)
        alpha = a / 255
        cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)

# --- Start video capture ---
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

animated_cnn = None

with mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
) as hands:
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)  # Mirror image
        h, w, _ = frame.shape

        if animated_cnn is None:
            animated_cnn = RealisticCNNAnimation(frame.shape)

        img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(img_rgb)

        final_label = "..."
        final_conf = 0.0

        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                # Get bounding box of hand
                x_coords = [lm.x * w for lm in hand_landmarks.landmark]
                y_coords = [lm.y * h for lm in hand_landmarks.landmark]
                x_min, x_max = int(min(x_coords)) - 20, int(max(x_coords)) + 20
                y_min, y_max = int(min(y_coords)) - 20, int(max(y_coords)) + 20
                x_min, y_min = max(0, x_min), max(0, y_min)
                x_max, y_max = min(w, x_max), min(h, y_max)

                roi = frame[y_min:y_max, x_min:x_max]
                if roi.size == 0:
                    continue

                # Prepare image for HF model - no resizing
                roi_rgb = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)
                pil_img = Image.fromarray(roi_rgb).convert("RGB")

                inputs = processor(images=pil_img, return_tensors="pt")
                for k, v in inputs.items():
                    inputs[k] = v.to(device)

                with torch.no_grad():
                    outputs = model(**inputs)
                    logits = outputs.logits
                    probs = torch.nn.functional.softmax(logits, dim=-1).squeeze().cpu().numpy()

                class_idx = int(np.argmax(probs))
                confidence = float(probs[class_idx])
                label = model.config.id2label[class_idx]

                pred_buffer.append((label, confidence))

                # Draw bounding box and landmarks
                cv2.rectangle(frame, (x_min, y_min), (x_max, y_max), (0, 255, 0), 2)
                mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

        # Smooth prediction using buffer
        if len(pred_buffer) > 0:
            label_confidence = {}
            for lbl, conf in pred_buffer:
                label_confidence.setdefault(lbl, []).append(conf)
            avg_conf = {lbl: sum(conf_list)/len(conf_list) for lbl, conf_list in label_confidence.items()}
            final_label = max(avg_conf, key=avg_conf.get)
            final_conf = avg_conf[final_label]

        # Display prediction text
        text = f"Pred: {final_label} ({final_conf*100:.1f}%)"
        cv2.putText(frame, text, (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)

        # Draw animated CNN visualization
        animated_cnn.draw(frame)

        cv2.imshow("ASL Live (HF Model + Realistic CNN Animation)", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()

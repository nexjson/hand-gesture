import cv2
import mediapipe as mp
import numpy as np
import math

# --- Inisialisasi MediaPipe Hands ---
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(min_detection_confidence=0.7, min_tracking_confidence=0.7, max_num_hands=2)
mp_draw = mp.solutions.drawing_utils

# --- Buka Webcam ---
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Error: Tidak bisa membuka video stream.")
    exit()

# Dapatkan ukuran frame
success, temp_frame = cap.read()
if not success:
    print("Error: Tidak bisa membaca frame.")
    exit()
h, w, _ = temp_frame.shape

# --- Fungsi Helper untuk Overlay Gambar ---
def overlay_image_alpha(background, overlay, x, y, alpha_mask):
    """Menumpangkan gambar overlay (dengan transparansi) ke background."""
    bg_h, bg_w, _ = background.shape
    ov_h, ov_w, _ = overlay.shape
    y1, y2 = max(0, y), min(bg_h, y + ov_h)
    x1, x2 = max(0, x), min(bg_w, x + ov_w)
    ov_y1, ov_y2 = max(0, -y), min(ov_h, bg_h - y)
    ov_x1, ov_x2 = max(0, -x), min(ov_w, bg_w - x)
    if ov_x2 - ov_x1 <= 0 or ov_y2 - ov_y1 <= 0:
        return background
    background_roi = background[y1:y2, x1:x2]
    overlay_roi = overlay[ov_y1:ov_y2, ov_x1:ov_x2]
    alpha_roi = alpha_mask[ov_y1:ov_y2, ov_x1:ov_x2]
    for c in range(0, 3):
        background_roi[:, :, c] = (background_roi[:, :, c] * (1 - alpha_roi) +
                                   overlay_roi[:, :, c] * alpha_roi)
    return background

# --- Fungsi untuk memuat dan memproses gambar bahan ---
def load_ingredient(path, size=(100, 100)):
    """Memuat gambar, mengubah ukuran, dan memisahkan BGR dan Alpha."""
    try:
        img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        if img is None:
            raise FileNotFoundError(f"File tidak ditemukan di {path}")
        
        img_resized = cv2.resize(img, size, interpolation=cv2.INTER_AREA)
        
        if img_resized.shape[2] == 4:
            bgr = img_resized[:, :, 0:3]
            alpha = img_resized[:, :, 3] / 255.0
        else:
            bgr = img_resized
            alpha = np.ones(img_resized.shape[0:2], dtype=np.float32)
        return {"bgr": bgr, "alpha": alpha, "w": size[0], "h": size[1]}
    except Exception as e:
        print(f"Error memuat {path}: {e}")
        return None

# --- Muat Semua Aset Gambar ---
ingredient_size = (100, 100)
juice_size = (200, 200)

ingredients = {
    # Asumsi file-file ini ada
    "beringin": load_ingredient('beringin.png', ingredient_size),
    "batubara": load_ingredient('batubara.png', ingredient_size),
    "spbu": load_ingredient('spbu.png', ingredient_size),
    "gas": load_ingredient('gas.png', ingredient_size),
}
final_juice = load_ingredient('bahlul.png', juice_size)

# Cek jika ada gambar yang gagal dimuat
if any(v is None for v in ingredients.values()) or final_juice is None:
    print("Beberapa gambar gagal dimuat. Pastikan semua file .png ada.")
    cap.release()
    exit()

# --- Atur Posisi Awal Bahan (Meja Bahan di ATAS) ---
ingredient_positions = {
    "beringin": (int(w/2) - 260, 20),
    "batubara":  (int(w/2) - 130, 20),
    "spbu":  (int(w/2) + 0, 20),
    "gas":    (int(w/2) + 130, 20),
}

# --- Variabel Status Game ---
game_state = "collecting" # collecting, blending (holding state), done
held_ingredient = None
ingredients_in_blender = set()
all_ingredients = set(ingredients.keys())

# Posisi tangan
right_hand_tip = None
left_hand_palm = None
left_hand_fist = False
left_hand_open = False

# --- Variabel untuk Cooldown Reset ---
reset_cooldown = 0

print("Game Dimulai! Ambil bahan dengan tangan kanan, letakkan di tangan kiri.")
print("Gestur 'Peace' (✌️) tangan kanan untuk reset, 'Esc' untuk keluar.")

# --- Main Loop ---
while cap.isOpened():
    success, image = cap.read()
    if not success:
        continue

    image = cv2.flip(image, 1)
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    results = hands.process(image_rgb)
    
    # --- Kurangi Cooldown Reset ---
    if reset_cooldown > 0:
        reset_cooldown -= 1
    
    # Reset posisi tangan setiap frame
    right_hand_tip = None
    right_hand_peace_sign = False
    left_hand_palm = None
    left_hand_fist = False
    left_hand_open = False
    
    overlay_image = image.copy()

    # --- Deteksi Tangan Kanan dan Kiri ---
    if results.multi_hand_landmarks and results.multi_handedness:
        for hand_landmarks, handedness in zip(results.multi_hand_landmarks, results.multi_handedness):
            label = handedness.classification[0].label
            
            index_tip = hand_landmarks.landmark[mp_hands.HandLandmark.INDEX_FINGER_TIP]
            index_tip_px = (int(index_tip.x * w), int(index_tip.y * h))

            if label == "Right": # TANGAN KANAN
                right_hand_tip = index_tip_px
                # cv2.circle(image, right_hand_tip, 10, (0, 0, 255), -1) # Dihapus
                
                # Deteksi Peace Sign untuk Reset
                middle_tip = hand_landmarks.landmark[mp_hands.HandLandmark.MIDDLE_FINGER_TIP]
                ring_tip = hand_landmarks.landmark[mp_hands.HandLandmark.RING_FINGER_TIP]
                pinky_tip = hand_landmarks.landmark[mp_hands.HandLandmark.PINKY_TIP]
                index_mcp = hand_landmarks.landmark[mp_hands.HandLandmark.INDEX_FINGER_MCP]
                middle_mcp = hand_landmarks.landmark[mp_hands.HandLandmark.MIDDLE_FINGER_MCP]
                ring_mcp = hand_landmarks.landmark[mp_hands.HandLandmark.RING_FINGER_MCP]
                pinky_mcp = hand_landmarks.landmark[mp_hands.HandLandmark.PINKY_MCP]

                is_index_up = index_tip.y < index_mcp.y - 0.02
                is_middle_up = middle_tip.y < middle_mcp.y - 0.02
                is_ring_down = ring_tip.y > ring_mcp.y
                is_pinky_down = pinky_tip.y > pinky_mcp.y

                if is_index_up and is_middle_up and is_ring_down and is_pinky_down:
                    right_hand_peace_sign = True

            elif label == "Left": # TANGAN KIRI
                palm_center_x = (hand_landmarks.landmark[mp_hands.HandLandmark.WRIST].x + 
                                 hand_landmarks.landmark[mp_hands.HandLandmark.MIDDLE_FINGER_MCP].x) / 2
                palm_center_y = (hand_landmarks.landmark[mp_hands.HandLandmark.WRIST].y + 
                                 hand_landmarks.landmark[mp_hands.HandLandmark.MIDDLE_FINGER_MCP].y) / 2
                left_hand_palm = (int(palm_center_x * w), int(palm_center_y * h))
                # cv2.circle(image, left_hand_palm, 20, (255, 0, 0), -1) # Dihapus

                # Logika Deteksi Tangan Kiri (Fist / Open)
                index_tip_y = hand_landmarks.landmark[mp_hands.HandLandmark.INDEX_FINGER_TIP].y
                index_mcp_y = hand_landmarks.landmark[mp_hands.HandLandmark.INDEX_FINGER_MCP].y
                middle_tip_y = hand_landmarks.landmark[mp_hands.HandLandmark.MIDDLE_FINGER_TIP].y
                middle_mcp_y = hand_landmarks.landmark[mp_hands.HandLandmark.MIDDLE_FINGER_MCP].y
                ring_tip_y = hand_landmarks.landmark[mp_hands.HandLandmark.RING_FINGER_TIP].y
                ring_mcp_y = hand_landmarks.landmark[mp_hands.HandLandmark.RING_FINGER_MCP].y

                if (middle_tip_y > middle_mcp_y and 
                    index_tip_y > index_mcp_y and 
                    ring_tip_y > ring_mcp_y):
                    left_hand_fist = True
                
                elif (middle_tip_y < middle_mcp_y - 0.02 and 
                      index_tip_y < index_mcp_y - 0.02 and 
                      ring_tip_y < ring_mcp_y - 0.02):
                    left_hand_open = True


    # --- Logika Reset via Gestur ---
    if right_hand_peace_sign and reset_cooldown == 0:
        print("Game di-reset (via gesture)!")
        game_state = "collecting"
        held_ingredient = None
        ingredients_in_blender = set()
        reset_cooldown = 30
    
    if reset_cooldown > 0:
        # cv2.putText(overlay_image, "RESET!", ... ) # Dihapus
        pass


    # --- Logika Game State ---

    # 1. STATE: COLLECTING
    if game_state == "collecting":
        # Tampilkan bahan-bahan yang BELUM diambil
        for name, pos in ingredient_positions.items():
            if name not in ingredients_in_blender and name != held_ingredient:
                img_data = ingredients[name]
                overlay_image = overlay_image_alpha(overlay_image, img_data["bgr"], pos[0], pos[1], img_data["alpha"])

        # Logika "Mengambil" Bahan
        if right_hand_tip and held_ingredient is None:
            for name, pos in ingredient_positions.items():
                if name not in ingredients_in_blender:
                    dist = math.sqrt((right_hand_tip[0] - (pos[0] + 50))**2 + (right_hand_tip[1] - (pos[1] + 50))**2)
                    if dist < 50:
                        held_ingredient = name
                        print(f"Mengambil {name}!")
                        break

        # Logika "Membawa" Bahan
        if held_ingredient:
            if right_hand_tip is not None:
                img_data = ingredients[held_ingredient]
                overlay_image = overlay_image_alpha(overlay_image, img_data["bgr"], 
                                                    right_hand_tip[0] - 50, right_hand_tip[1] - 50, 
                                                    img_data["alpha"])

                # Logika "Menjatuhkan" Bahan
                if left_hand_palm:
                    dist_to_left_palm = math.sqrt((right_hand_tip[0] - left_hand_palm[0])**2 + (right_hand_tip[1] - left_hand_palm[1])**2)
                    
                    if dist_to_left_palm < 120:
                        # cv2.circle(overlay_image, left_hand_palm, 40, (0, 255, 0), 4) # Dihapus
                        
                        print(f"Menjatuhkan {held_ingredient} ke tangan kiri!")
                        ingredients_in_blender.add(held_ingredient)
                        held_ingredient = None
                        
                        if ingredients_in_blender == all_ingredients:
                            print("Semua bahan terkumpul! Sekarang, kepalkan tanganmu.")
                            game_state = "blending"
            
    # 2. STATE: BLENDING (HOLDING STATE - HARUS MENGEPAL DULU,  TIDAK TAMPIL)
    elif game_state == "blending":
        # cv2.putText(overlay_image, "Kepalkan Tangan (Proses Selesai)", ...) # Dihapus
        
        if left_hand_fist:
            print("Proses selesai. Siap tampilkan .")
            game_state = "done"

    # 3. STATE: DONE (Tampilkan/Sembunyikan )
    elif game_state == "done":
        # cv2.putText(overlay_image, "  Siap!", ...) # Dihapus
        
        #  HANYA TAMPIL JIKA TANGAN BENAR-BENAR TERBUKA
        if left_hand_open and left_hand_palm:
            overlay_image = overlay_image_alpha(overlay_image, final_juice["bgr"], 
                                                left_hand_palm[0] - 100, 
                                                left_hand_palm[1] - 200, 
                                                final_juice["alpha"])
            # cv2.putText(overlay_image, "Tangan Terbuka:  TAMPIL!", ...) # Dihapus

        elif left_hand_fist:
            # cv2.putText(overlay_image, "Tangan Mengepal:  SEMBUNYI!", ...) # Dihapus
            pass


    # Tampilkan frame hasil
    cv2.imshow('Kelompok Karya', overlay_image)

    key = cv2.waitKey(5) & 0xFF
    if key == 27:
        break
    elif key == ord('r'):
        print("Game di-reset (via keyboard)!")
        game_state = "collecting"
        held_ingredient = None
        ingredients_in_blender = set()
        reset_cooldown = 30

cap.release()
cv2.destroyAllWindows()
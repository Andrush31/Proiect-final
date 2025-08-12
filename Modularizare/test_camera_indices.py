  import cv2

print("Testing camera indices 0-5...")
for idx in range(6):
    print(f"\nTrying camera index {idx}...")
    cap = cv2.VideoCapture(idx)
    if not cap.isOpened():
        print(f"  Index {idx}: Cannot open camera.")
        continue
    ret, frame = cap.read()
    if not ret or frame is None:
        print(f"  Index {idx}: Opened but cannot read frame.")
        cap.release()
        continue
    print(f"  Index {idx}: Success! Showing frame. Press any key to close window.")
    cv2.imshow(f'Camera {idx}', frame)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
    cap.release()
print("\nDone testing camera indices.")
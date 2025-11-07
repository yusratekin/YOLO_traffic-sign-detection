from ultralytics import YOLO
import cv2


# modeli yukle

model = YOLO('runs/detect/traffic_sign_model/weights/best.pt')

# Test edilecek gorselin yuklenmesi
image_path = 'test01.png'
image = cv2.imread(image_path)

# Image tahmini
results = model(image_path)[0]
print(results)


# Kutu cizimi
for box in results.boxes:
    # Kutu koordinatlarini al
    x1, y1, x2, y2 = map(int, box.xyxy[0])
    # Kutu ciz
    cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
    # Sinif etiketi ve guven skorunu al
    cls_id = int(box.cls[0])
    conf = box.conf[0]
    label = f"{results.names[cls_id]}: {conf:.2f}"
    # Etiketi kutunun ustune yaz
    cv2.putText(image, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

    cv2.imshow('Detected Traffic Signs', image)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

    # kaydet
    cv2.imwrite('detected_traffic_signs.jpg', image)
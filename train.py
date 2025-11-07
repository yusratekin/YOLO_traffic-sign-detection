'''
eo sensor: kamera, trafik kurallari, trafik isaretlerini tanimasi
otonom aracin en temel gorevi cevreyi tanimasidir. 
Bu nedenle, aracin etrafindaki nesneleri dogru sekilde tanimasi ve siniflandirmasi gerekir. 
Kamera tabanli goruntu isleme teknikleri kullanilarak, trafik isaretleri, yaya ve diger araclar gibi onemli nesneler tespit edilebilir. 
Bu bilgiler, aracin karar verme surecinde kritik rol oynar ve guvenli surus icin temel olusturur.    

YOLO (You Only Look Once) algoritmasi, gercek zamanli nesne tanima icin yaygin olarak kullanilan bir derin ogrenme modelidir.

'''
# Import Libraries
from ultralytics import YOLO

# Modeli sec, yolov8n nano modeli
model = YOLO("yolov8n.pt")

# Modeli egit
model.train(
    data = 'traffic-sign-detection/data.yaml', # yaml dosyasinda veri yollari ve siniflar tanimlidir
    epochs = 2, # egitim donem sayisi
    imgsz = 640, # resim boyutu
    batch = 16, # batch boyutu
    name = 'traffic_sign_model' ,# kayit edilecek model ismi
    lr0 = 0.01 ,# ogrenme hizi
    optimizer = 'SGD', # optimizasyon algoritmasi
    weight_decay = 0.0005, # agirlik cezasi overfittingi onlemek icin
    momentum = 0.935, # momentum degeri
    patience = 50, # erken durdurma sabri
    workers = 2, # veri yukleme isci sayisi
    device = 'cpu', # GPU kullanimi
    save = True, # egitim sonrasi modeli kaydet
    save_period = -1, # her donem kaydetme
    val = True, # dogrulama seti kullanarak egitimi degerlendir
    verbose = True # ayrintili cikti
)
'''

box loss: 0.1 - 03 
cls_loss 1'in altina inmeli
dfl_loss 0.1'in altina inmesi lazim (0.5-1.0 arasi iyi)
mAP50: 0.7'in ustunde olmali
mAP50-95: 0.4'ün ustunde olmali
R : 0.7'in ustunde olmali
'''

"""
                
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95)
                   all        219        260      0.758      0.667      0.778      0.606
                  hump         22         22      0.726      0.818       0.81      0.566
              no entry         30         34      0.788      0.529      0.614      0.464
         no overtaking         21         21      0.841      0.506      0.818      0.679
           no stopping         30         30      0.565      0.667      0.664      0.542
             no u turn         20         21      0.515      0.571       0.64      0.569
               parking         21         32      0.976      0.656      0.882       0.63
              roadwork         22         26      0.562      0.538      0.647      0.405
            roundabout         22         23      0.998      0.565      0.873       0.68
        speed limit 40         29         30      0.725      0.867      0.852      0.742
                  stop         20         21      0.883      0.952      0.983      0.789

# Egitim tamamlandiktan sonra test asamasinda kullanilacak kod ornegi

"""

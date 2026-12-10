# Chameleon – Yüz Dönüştürme ve Sanal Deneme Uygulaması

Chameleon, SENG 384 dersi kapsamında geliştirilen, görüntü işleme ve artırılmış gerçeklik (AR) tekniklerini bir araya getiren Flask tabanlı bir web uygulamasıdır.

Kullanıcılar fotoğraf yükleyebilir, web kamerası üzerinden anlık görüntü alabilir veya canlı kamera ile gerçek zamanlı yüz efektleri ve aksesuarlar deneyebilir. MediaPipe tabanlı yüz işaret noktaları (landmarks) kullanılarak görüntü dönüşümleri gerçekleştirilir ve uygulanan işlemlerin görüntü üzerindeki etkileri frekans analizi ve görüntü kalite metrikleriyle değerlendirilir.

## Özellikler

- **Yüz Tespiti ve Ön İşleme:** Yüz tespiti, landmark çıkarımı ve görüntü normalizasyonu.
- **Yüz Dönüşümleri (Face Warping):** Yüz inceltme, ifade değiştirme ve üçgenleme tabanlı geometrik deformasyon.
- **Makyaj Efektleri:** Ruj, allık, eyeliner, far, kirpik, kaş düzenleme ve göz rengi değiştirme.
- **Yüz Efektleri:** Yaşlandırma, çil, sakal, bıyık ve saç modeli uygulamaları.
- **Sanal Aksesuar Deneme:** Şapka, gözlük, küpe, kolye ve piercing efektleri.
- **Maske Filtreleri:** Tavuskuşu, kelebek, inci, kristal ve ejderha maskeleri.
- **Gerçek Zamanlı AR Try-On:** Canlı kamera üzerinden yüz efektleri ve aksesuar deneme.
- **Frekans Alanı Analizi:** Fourier faz ve genlik analizi, frekans filtreleri ve FFT metrikleri.
- **Görüntü Kalite Analizi:** MSE, RMSE, PSNR, SSIM ve korelasyon metrikleri.
- **Kullanıcı Yönetimi:** Kayıt, giriş ve işlem geçmişi.
- **Dışa Aktarma:** İşlenmiş görüntülerin ve analiz sonuçlarının dışa aktarılması.

## Kullanılan Teknolojiler

| Kategori | Teknolojiler |
|---|---|
| Programlama | Python 3.11, JavaScript |
| Backend | Flask |
| Frontend | HTML, CSS, JavaScript, Jinja2 |
| Görüntü İşleme | OpenCV, MediaPipe, NumPy, scikit-image |
| Yapay Zekâ | PyTorch, Transformers, SegFormer, Ultralytics YOLOv8-pose |
| Veritabanı | MySQL, MariaDB |
| Test | pytest |
| Versiyon Kontrol | Git, GitHub |
| Dağıtım ve CI/CD | Docker, GitHub Actions, Microsoft Azure |

## Görüntü İşleme Teknikleri

Uygulamada aşağıdaki görüntü işleme ve dijital sinyal işleme tekniklerinden yararlanılmıştır:

- Yüz tespiti ve landmark tabanlı görüntü işleme
- Maskeleme ve ilgi bölgesi (ROI) belirleme
- Gaussian filtreleme
- Alpha blending
- Geometrik dönüşümler ve üçgenleme
- Görüntü segmentasyonu
- Hızlı Fourier Dönüşümü (FFT)
- Frekans alanı filtreleme
- Görüntü kalite metrikleri

## Proje Yapısı

```
backend/
├── app.py
├── routes/
└── modules/
    ├── landmark/
    ├── warping/
    ├── filters/
    ├── makeup/
    ├── hair/
    ├── hat_glasses/
    ├── accessories/
    ├── beard/
    ├── moustache/
    ├── frequency/
    ├── input/
    ├── utils/
    └── db.py

analysis/              # FFT ve görüntü analiz metrikleri
templates/             # Jinja2 HTML şablonları
static/                # CSS, JavaScript ve görsel dosyalar
tests/                 # Otomatik testler
facial_app.sql         # Veritabanı şeması
requirements.txt       # Python bağımlılıkları
Dockerfile
docker-compose.yml
```

## Kurulum ve Çalıştırma

### Docker ile Kurulum (Önerilen)

Docker ve Docker Compose kurulu olmalıdır. Proje kök dizininde:

```bash
docker compose up --build
```

Uygulamaya http://localhost:5001 adresinden erişebilirsiniz. MariaDB veritabanı şeması `facial_app.sql` dosyası kullanılarak otomatik olarak oluşturulur.

### Yerel Kurulum

**1. Sanal ortam oluşturma**

```bash
python -m venv .venv
```

Windows (PowerShell):

```powershell
.\.venv\Scripts\Activate.ps1
```

Linux / macOS:

```bash
source .venv/bin/activate
```

**2. Bağımlılıkları yükleme**

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

**3. Veritabanı kurulumu**

- MySQL veya MariaDB sunucusunu başlatın.
- `facial_app.sql` dosyasını veritabanına içe aktarın.
- Veritabanı bağlantı bilgilerini kontrol edin; gerekirse ortam değişkenlerini güncelleyin.

**4. Uygulamayı çalıştırma**

Proje kök dizininde:

```bash
python -m backend.app
```

Tarayıcıdan http://localhost:5001 adresine gidin.

## Ortam Değişkenleri

| Değişken | Varsayılan Değer | Açıklama |
|---|---|---|
| `DB_HOST` | `127.0.0.1` | Veritabanı sunucusu |
| `DB_PORT` | `3307` | Veritabanı portu |
| `DB_USER` | `root` | Veritabanı kullanıcı adı |
| `DB_PASSWORD` | *(boş)* | Veritabanı şifresi |
| `DB_NAME` | `facial_app` | Veritabanı adı |
| `DB_SSL_CA` | — | Bulut veritabanı SSL sertifika yolu |
| `SECRET_KEY` | `change-this-secret` | Flask oturum anahtarı |
| `PORT` | `5001` | Uygulama portu |

> Yerel veritabanı farklı bir port kullanıyorsa `DB_PORT` değeri güncellenmelidir. Üretim ortamında varsayılan oturum anahtarı ve veritabanı kimlik bilgileri güvenli değerlerle değiştirilmelidir.

## Testler

```bash
pytest tests/
```

## CI/CD ve Dağıtım

Projenin dağıtım süreci GitHub Actions, Docker ve Microsoft Azure kullanılarak yapılandırılmıştır. `main` dalına yapılan her push sonrasında `.github/workflows/deploy.yml` üzerinden:

1. Docker imajı oluşturulur.
2. İmaj Docker Hub'a gönderilir.
3. Uygulama Microsoft Azure'a dağıtılır.

Dağıtım için gerekli GitHub Secrets:

- `DOCKERHUB_USERNAME`
- `DOCKERHUB_TOKEN`
- Azure dağıtım bilgileri

## Akademik Bilgiler

- **Üniversite:** Ankara Bilim Üniversitesi
- **Bölüm:** Bilgisayar Mühendisliği
- **Ders:** SENG 384
- **Proje:** Chameleon – Yüz Dönüştürme ve Sanal Deneme Uygulaması

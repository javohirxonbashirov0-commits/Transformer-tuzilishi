# Transformer-tuzilishi
# Transformer architecture from Scratch (PyTorch) 🚀

Ushbu loyihada zamonaviy Sun'iy Intellekt (NLP) olamining asosi bo'lgan **Transformer** arxitekturasi PyTorch kutubxonasi yordamida noldan (from scratch) amalga oshirilgan. Loyiha "Attention is All You Need" maqolasidagi original tuzilmaga asoslangan.

## 📌 Loyiha haqida
Loyihaning asosiy maqsadi Transformer modelining ichki ishlash mexanizmlarini, xususan **Multi-Head Attention**, **Encoder-Decoder ulanishi** va **Masking** jarayonlarini tushunish va amaliyotda qo'llashdir.

## 🏗 Arxitektura qismlari

Model quyidagi 5 ta asosiy komponentdan iborat:

1.  **Multi-Head Attention:** So'zlar orasidagi kontekstual bog'liqlikni aniqlash.
2.  **Feed-Forward Network:** Har bir tokenning xususiyatlarini chuqur tahlil qilish.
3.  **Positional Encoding:** So'zlarning ketma-ketlik tartibini matematik (sin/cos) ifodalash.
4.  **Encoder Block:** Kirish matnini tushunish va vektor ko'rinishiga o'tkazish.
5.  **Decoder Block:** Encoder ma'lumoti va Masked Attention yordamida yangi matn generatsiya qilish.



## 🛠 Texnologiyalar
* **Python 3.x**
* **PyTorch** (Deep Learning framework)
* **NumPy** (Matematik hisob-kitoblar)

## 🚀 Modelni ishga tushirish

Modelni yaratish va test qilish uchun quyidagi koddan foydalanishingiz mumkin:

```python
from model import Transformer

# Model parametrlarini sozlash
model = Transformer(
    src_vocab=1000, 
    trg_vocab=1000, 
    d_model=512, 
    num_heads=8, 
    num_layers=6, 
    d_ff=2048, 
    max_len=100
)

# Test ma'lumotlari
src = torch.randint(0, 1000, (1, 10))
trg = torch.randint(0, 1000, (1, 12))

# Forward pass
output = model(src, trg)
print(f"Natija shakli: {output.shape}") # torch.Size([1, 12, 1000])

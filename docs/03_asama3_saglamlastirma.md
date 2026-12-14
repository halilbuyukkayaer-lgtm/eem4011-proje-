# Aşama 3 sonuçlarının sağlaması

34 kayıt, 24 kişi grubu ve kişi bazlı beş katlı sınama kullanıldı. Eşikler yalnız eğitim kişilerinde seçildi; aşağıdaki ortak dakika hesabında eşikler yeniden ayarlanmadı.

| Yöntem | Değerlendirilen dakika | BA | F1 | Kişi bazlı %95 BA güven aralığı |
| --- | ---: | ---: | ---: | --- |
| Ham SDNN eşiği | 16.375 | 0,6233 | 0,5879 | 0,5091–0,7110 |
| Ham ln(SDNN/RMSSD) eşiği | 16.375 | 0,6614 | 0,5914 | 0,5965–0,7212 |
| Süzülmüş SDNN eşiği — ortak dakika baseline | 16.375 | 0,6032 | 0,5731 | 0,4898–0,6989 |
| Süzülmüş ln(SDNN/RMSSD) eşiği | 16.375 | 0,6780 | 0,6336 | 0,6174–0,7477 |
| Lojistik regresyon: RR ortalaması + RMSSD + R genliği standart sapması + SDNN | 16.375 | 0,7033 | 0,6470 | 0,6071–0,7968 |
| **Ek duyarlılık analizi:** Süzülmüş ln(SDNN/RMSSD), yalnız gerçekten ardışık RR çiftleri | 16.375 | 0,6829 | 0,6398 | Bu ek deney için hesaplanmadı |

Formda kullanılacak süzülmüş SDNN baseline'ı **tüm 16.579 dakikada BA 0,6065 ≈ 0,607**. Aşama 2'nin sekiz kayıtlık pilot sonucu **0,589** ayrı satırda kalır. Aynı 16.375 dakikadaki baseline 0,6032'dir; iki sayı farklı değerlendirme kümelerinden gelir.

Lojistik regresyonda 16.375 dakika geçerli, 204 dakika dışarıdadır. Ham kuralda bu ortak dakikaların 1.726'sında özellik yoktur; mevcut kural bu durumları “apne yok” kabul eder. Süzülmüş kural ile lojistik regresyonun yüzde 95 güven aralıkları örtüştüğü için modelin kesin üstünlüğü gösterilmemiştir.

En iyi lojistik regresyon modeli **Temel 3 + SDNN** için hata oranı en yüksek kayıtlar `a18` (408/489 hata), `a02` (416/528 hata) ve `a09` (311/495 hata) olmuştur. Hata oranına göre sıralanmıştır; sonuçlar [06 kodunun](../kod/06_groupkfold_lojistik.py) ürettiği yerel `veri/06_en_kotu_3_kayit.csv` dosyasından alınmıştır.

Eski RMSSD hesabı aralık dışı R–R değerleri atıldıktan sonra kalanları komşu kabul ediyordu. Ayrı 10 numaralı keşifsel duyarlılık deneyi yalnız gerçekten ardışık ve ikisi de geçerli çiftleri kullandı; ortak dakikada BA 0,6780'den 0,6829'a çıktı. Yeni oran iki ortak dakikada hesaplanamadı ve bu dakikalar mevcut kural gibi “apne yok” kabul edildi. Eşik yine eğitim kişilerinde seçildi; önceki hesap ve sonuç dosyaları silinmedi. Bu ek deney ana sonucun yerine geçmez.

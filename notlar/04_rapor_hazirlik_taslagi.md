# 2242 / TEKNOFEST hazırlığı için araştırma raporu taslağı

Bu metin mevcut deneyin kısa bilimsel özetidir; yarışma veya başvuru şablonuna uyarlanmış son metin değildir.

## Başlık

Tek kanallı elektrokardiyogramdan dakikalık uyku apnesi işaretlemede R–R değişkenliği eşiklerinin kişi bazlı karşılaştırılması

## Araştırma sorusu

Süzülmüş elektrokardiyogramdan hesaplanan `ln(SDNN/RMSSD)` eşiği, SDNN eşiğine göre yeni kişi gruplarındaki apne dakikalarını daha iyi ayırıyor mu? Basit bir lojistik regresyon bu eşik kurallarına göre ne kadar ek başarı sağlıyor?

## Veri ve yöntem

[PhysioNet Apnea-ECG Database v1.0.0](https://physionet.org/content/apnea-ecg/1.0.0/) içindeki dakikalık etiketi açık 35 öğrenme kaydından, aynı orijinal kaydın tekrarı olan `c05` çıkarıldı. Kalan 34 kayıt, `additional-information.txt` eşleşmelerine göre 24 kişi grubuna ayrıldı. Tek kanallı sinyalin ham ve 5–20 hertz süzülmüş biçimlerinde R tepeleri bulundu; dakika düzeyinde SDNN ve RMSSD hesaplandı. Dört eşik kuralında eşikler yalnız eğitim kişilerinden seçildi. Aynı kişi bazlı beş kat, üç lojistik regresyon özellik seti için kullanıldı; ölçekleme yalnız eğitim bölümünde öğrenildi. Ana ölçüt dengeli doğruluk, yardımcı ölçüt F1 puanıdır.

## Sonuçlar

İlk sekiz kayıtlık pilotta SDNN baseline BA **0,589** idi. 34 kayıtlık kişi bazlı deneyde süzülmüş SDNN baseline bütün 16.579 dakikada **0,607** oldu. Lojistik regresyonun kullanabildiği aynı 16.375 dakikada süzülmüş SDNN **0,603**, süzülmüş `ln(SDNN/RMSSD)` **0,678** ve en iyi lojistik regresyon (**RR ortalaması, RMSSD, R genliği standart sapması, SDNN**) **0,703** BA verdi. Son iki yöntemin kişi bazlı yüzde 95 güven aralıkları sırasıyla **0,617–0,748** ve **0,607–0,797** olarak örtüştü. En iyi modelde hata oranı en yüksek kayıtlar `a18`, `a02` ve `a09` idi.

Yalnız gerçekten ardışık ve geçerli R–R çiftleriyle RMSSD hesaplanan ayrı keşifsel duyarlılık analizinde oran kuralının aynı dakikalardaki BA değeri **0,6829** oldu; ana deneyin **0,6780** değeri korunmuştur.

## Yorum ve sınırlar

Süzme, özelliği hesaplanamayan dakikaları ham kolda **1.920** iken süzülmüş kolda **204** düzeyine indirdi. Ancak süzülmüş SDNN eşiği tek başına en iyi yöntem değildi. Oran kuralı SDNN baseline'ından yüksek BA verdi. Lojistik regresyonun nokta tahmini daha yüksek olsa da güven aralıklarının örtüşmesi kesin üstünlük iddiasını desteklemez. Ham kuralların ortak dakika kümesindeki 1.726 dakikada özellik üretememesi karşılaştırmanın bir başka sınırıdır. Kişi grupları açık dosyadaki demografik eşleşmelerden kurulmuştur; dış veri kümesinde genelleme henüz sınanmamıştır. Bu çalışma klinik tanı aracı doğrulaması değildir.

## Üç şeklin görevi

Şekil 1 süzmenin R tepesi işaretlerini nasıl değiştirdiğini, Şekil 2 aynı dakikalardaki sonuçları ve belirsizliği, Şekil 3 ise bir sınama kaydındaki gerçek A/N etiketleri ile eğitim eşiğini gösterir. Açıklamalar [jüri şekilleri notunda](02_juri_sekilleri.md) bulunur.

## Özgeçmiş cümlesi taslağı

PhysioNet Apnea-ECG açık verisindeki 34 kaydı 24 kişi grubunda değerlendirerek ham ve süzülmüş R–R değişkenliği eşiklerini lojistik regresyonla aynı 16.375 dakikada karşılaştırdım; kişi bazlı beş katlı sınamada en iyi modelle 0,703 dengeli doğruluk elde ettim.

# Aşama 3 jüri şekilleri

1. **Şekil 1:** `sekil1_a02_ham_suzulmus.png`, aynı 10 saniyelik bölümde ham ve süzülmüş elektrokardiyogramdaki R tepesi işaretlerini gösterir.
2. **Şekil 2:** `07_asama3_model_karsilastirmasi.png`, aynı 16.375 dakikada dört eşik kuralı ile üç lojistik regresyon modelinin dengeli doğruluğunu ve kişi bazlı yüzde 95 güven aralıklarını gösterir.
3. **Şekil 3:** `09_a02_test_kisisi_esik.png`, sınama kaydı `a02` üzerinde dakikalık `ln(SDNN/RMSSD)` değerlerini, gerçek A/N etiketlerini ve yalnız eğitim kişilerinden seçilmiş sabit eşiği gösterir.

Şekil 2'deki süzülmüş SDNN değeri, 16.375 ortak dakikada **0,603**; Aşama 3 formundaki tüm dakikalarla hesaplanmış baseline ise **0,607**'dir. `a02` kaydının şekil için seçilen aralığı yalnız etiket geçişini göstermeye yarar; eşik ve model ayarlarını değiştirmez.

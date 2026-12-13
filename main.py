import matplotlib.pyplot as plt
import pandas as pd
from statsmodels.tsa.stattools import adfuller
from statsmodels.tsa.arima.model import ARIMA
from sklearn.metrics import mean_absolute_error, mean_squared_error
import numpy as np
sales_data = [
    {"week": "2024-01-07", "sales": 215, "promotion": 0},
    {"week": "2024-01-14", "sales": 223, "promotion": 0},
    {"week": "2024-01-21", "sales": 228, "promotion": 1},
    {"week": "2024-01-28", "sales": 219, "promotion": 0},
    {"week": "2024-02-04", "sales": 235, "promotion": 0},
    {"week": "2024-02-11", "sales": 241, "promotion": 1},
    {"week": "2024-02-18", "sales": 238, "promotion": 0},
    {"week": "2024-02-25", "sales": 244, "promotion": 0},
    {"week": "2024-03-03", "sales": 252, "promotion": 0},
    {"week": "2024-03-10", "sales": 261, "promotion": 1},
    {"week": "2024-03-17", "sales": 255, "promotion": 0},
    {"week": "2024-03-24", "sales": 263, "promotion": 0},
    {"week": "2024-03-31", "sales": 268, "promotion": 0},
    {"week": "2024-04-07", "sales": 276, "promotion": 1},
    {"week": "2024-04-14", "sales": 271, "promotion": 0},
    {"week": "2024-04-21", "sales": 279, "promotion": 0},
    {"week": "2024-04-28", "sales": 284, "promotion": 0},
    {"week": "2024-05-05", "sales": 292, "promotion": 1},
    {"week": "2024-05-12", "sales": 287, "promotion": 0},
    {"week": "2024-05-19", "sales": 296, "promotion": 0},
    {"week": "2024-05-26", "sales": 301, "promotion": 0},
    {"week": "2024-06-02", "sales": 309, "promotion": 1},
    {"week": "2024-06-09", "sales": 304, "promotion": 0},
    {"week": "2024-06-16", "sales": 313, "promotion": 0},
    {"week": "2024-06-23", "sales": 318, "promotion": 0},
    {"week": "2024-06-30", "sales": 327, "promotion": 1},
    {"week": "2024-07-07", "sales": 321, "promotion": 0},
    {"week": "2024-07-14", "sales": 330, "promotion": 0},
    {"week": "2024-07-21", "sales": 335, "promotion": 0},
    {"week": "2024-07-28", "sales": 344, "promotion": 1},
    {"week": "2024-08-04", "sales": 338, "promotion": 0},
    {"week": "2024-08-11", "sales": 347, "promotion": 0}
]

df = pd.DataFrame(sales_data)

df["date"] = pd.to_datetime(df["week"], errors="coerce")

def veri_dogrula(df):
    df = df.copy()
    print("Veri doğrulama işlemi başlatılıyor...\n")
    print("Tarih değerleri kontrol ediliyor...")
    invalid_dates = df[df["date"].isna()]
    if invalid_dates.empty:
        print("Tarih değerleri doğrulandı.")
    else:
        print("Geçersiz tarih içeren satırlar:")
        print(invalid_dates)
        df = df.drop(index=invalid_dates.index)

    print("\nSales değerleri kontrol ediliyor...")
    df["sales"] = pd.to_numeric(df["sales"], errors="coerce")
    invalid_sales = df[df["sales"].isna() | (df["sales"] <= 0)]
    if invalid_sales.empty:
        print("Sales değerleri doğrulandı.")
    else:
        print("Hatalı sales değeri olan satırlar:")
        print(invalid_sales)
        df = df.drop(index=invalid_sales.index)

    print("\nPromotion değerleri kontrol ediliyor...")
    df["promotion"] = pd.to_numeric(df["promotion"], errors="coerce")
    invalid_promotion = df[~df["promotion"].isin([0, 1])]
    if invalid_promotion.empty:
        print("Promotion değerleri doğrulandı.")
    else:
        print("Hatalı promotion değeri olan satırlar:")
        print(invalid_promotion)
        df = df.drop(index=invalid_promotion.index)
        
    print("\nHaftalık kayıtlar kontrol ediliyor...")
    iso = df["date"].dt.isocalendar()
    weekly_counts = df.groupby([iso["year"], iso["week"]]).size()
    multiple_records_weeks = weekly_counts[weekly_counts > 1]
    if multiple_records_weeks.empty:
        print("Haftalık kayıtlar doğrulandı.")
    else:
        print("Birden fazla kayıt bulunan haftalar:")
        print(multiple_records_weeks)
        duplicate_week_mask = df.duplicated(subset=["date"], keep=False)
        df = df.drop(index=df.index[duplicate_week_mask])
    df = df.sort_values("date").reset_index(drop=True)
    print("\nVeri doğrulama işlemi tamamlandı.")
    print("Kalan kayıt sayısı:", len(df))
    return df
def veri_ayir(ts):
    train = ts.iloc[:-6]
    test = ts.iloc[-6:]
    return train, test
def duraganlik_testi(train):
    print("Durağanlık testi yapılıyor...")
    result = adfuller(train.dropna())
    print("ADF Test İstatistiği:", result[0])
    print("p-value:", result[1])
    if result[1] <= 0.05:
        print("Zaman serisi durağandır.")
        d = 0
    else:
        print("Zaman serisi durağan değildir.")
        d = 1
    return d
def arima_modeli_olustur(train, p, d, q):
    try:
        model = ARIMA(train, order=(p, d, q))
        model_fit = model.fit()
        print(f"ARIMA({p}, {d}, {q}) modeli başarıyla oluşturuldu.")
        return model_fit
    except Exception as e:
        print(f"ARIMA({p}, {d}, {q}) modeli oluşturulamadı: {e}")
        return None
def model_karsilastir(model, test):
    if model is None:
        return None
    try:
        predictions = model.forecast(steps=len(test))
        mae = mean_absolute_error(test, predictions)
        rmse = np.sqrt(mean_squared_error(test, predictions))
        return {
            "AIC": model.aic,
            "MAE": mae,
            "RMSE": rmse
        }
    except Exception as e:
        print("Model değerlendirme hatası:", e)
        return None
def residual_analizi(model):
    residuals = model.resid.dropna()
    print("Residual ortalaması:", residuals.mean().round(2))
    print("Residual standart sapması:", residuals.std().round(2))
    print("Residual mutlak ortalaması:", round(residuals.abs().mean(), 2))
    if abs(residuals.mean()) < 1:
        print("Residual ortalaması sıfıra yakındır.")
    else:
        print("Residual ortalaması sıfırdan uzaktır.")
    return residuals
def seri_ozeti(df):
    ozet = {
        "Toplam gözlem sayısı": len(df),
        "Başlangıç haftası": df["date"].min().strftime("%Y-%m-%d"),
        "Bitiş haftası": df["date"].max().strftime("%Y-%m-%d"),
        "Ortalama haftalık satış": round(df["sales"].mean(), 2),
        "Minimum satış": df["sales"].min(),
        "Maksimum satış": df["sales"].max(),
        "Promosyonlu hafta sayısı": int(df["promotion"].sum())
    }
    return ozet
def trend_yorumla(df):
    df = df.sort_values("date").copy()

    df["moving_average"] = df["sales"].rolling(window=4).mean()

    ilk_ortalama = df["sales"].head(4).mean()
    son_ortalama = df["sales"].tail(4).mean()

    artis_orani = ((son_ortalama - ilk_ortalama) / ilk_ortalama) * 100

    promosyonlu = df[df["promotion"] == 1]["sales"].mean()
    promosyon_suz = df[df["promotion"] == 0]["sales"].mean()

    print("İlk 4 haftanın ortalama satışı:", round(ilk_ortalama, 2))
    print("Son 4 haftanın ortalama satışı:", round(son_ortalama, 2))
    print("Satış değişim oranı:", round(artis_orani, 2), "%")

    if artis_orani > 0:
        print("Trend yorumu: Satışlar genel olarak artış eğilimindedir.")
    elif artis_orani < 0:
        print("Trend yorumu: Satışlar genel olarak düşüş eğilimindedir.")
    else:
        print("Trend yorumu: Satışlar genel olarak sabit seyretmektedir.")

    print("Promosyonlu haftaların ortalama satışı:", round(promosyonlu, 2))
    print("Promosyonsuz haftaların ortalama satışı:", round(promosyon_suz, 2))

    if promosyonlu > promosyon_suz:
        print("Promosyonlu haftalarda ortalama satış daha yüksektir.")
    else:
        print("Promosyonlu haftalarda ortalama satış daha yüksek değildir.")

    return df
    
def fark_al(train):
    fark_serisi = train.diff().dropna()

    print("Fark alma işlemi tamamlandı.")
    print("Fark öncesi gözlem sayısı:", len(train))
    print("Fark sonrası gözlem sayısı:", len(fark_serisi))
    print("Fark serisi ortalaması:", round(fark_serisi.mean(), 2))
    print("Fark serisi standart sapması:", round(fark_serisi.std(), 2))

    result = adfuller(fark_serisi)

    print("Fark serisi ADF p-value:", round(result[1], 4))

    if result[1] <= 0.05:
        print("Fark alma sonrası seri durağan hale gelmiştir.")
    else:
        print("Fark alma sonrası seri hâlâ durağan değildir.")

    return fark_serisi
def is_yorumu(forecast):
    ilk_tahmin = forecast.iloc[0]
    son_tahmin = forecast.iloc[-1]
    toplam_tahmin = forecast.sum()

    degisim = ((son_tahmin - ilk_tahmin) / ilk_tahmin) * 100

    print("\nİŞ YORUMU")
    print("4 haftalık toplam tahmini satış:", round(toplam_tahmin, 2))
    print("Haftalık ortalama tahmini satış:", round(forecast.mean(), 2))

    if degisim > 0:
        print("Önümüzdeki haftalarda satışların artması beklenmektedir.")
        print("Talep artışına karşı stok seviyesi gözden geçirilmelidir.")
    elif degisim < 0:
        print("Önümüzdeki haftalarda satışların azalması beklenmektedir.")
        print("Fazla stok oluşmaması için sipariş miktarları gözden geçirilmelidir.")
    else:
        print("Satışların benzer seviyelerde seyretmesi beklenmektedir.")
        print("Mevcut stok planlaması korunabilir.")

    
df = veri_dogrula(df)

print("\nTemizlenmiş veri seti:")
print(df.head())
print("\nVeri seti bilgileri:")
print(df.info())

ts = df.set_index("date")["sales"]
ts = ts.asfreq("W-SUN")
plt.figure(figsize=(12, 5))
plt.plot(ts)
plt.title("Haftalık Satış Miktarları")
plt.xlabel("Tarih")
plt.ylabel("Satış")
plt.grid()
plt.show()
train, test = veri_ayir(ts)
d = duraganlik_testi(train)
print("Differencing:", d)
model_1 = arima_modeli_olustur(train, 1, d, 1)
model_2 = arima_modeli_olustur(train, 2, d, 1)
sonuc_1 = model_karsilastir(model_1, test)
sonuc_2 = model_karsilastir(model_2, test)
sonuclar = []
if sonuc_1 is not None:
    sonuclar.append({
        "Model": "ARIMA(1,d,1)",
        **sonuc_1
    })
if sonuc_2 is not None:
    sonuclar.append({
        "Model": "ARIMA(2,d,1)",
        **sonuc_2
    })
if sonuclar:
    karsilastirma_df = pd.DataFrame(sonuclar)
    print(karsilastirma_df.to_string(index=False))
    en_iyi_model_index = karsilastirma_df["RMSE"].idxmin()
    en_iyi_model_adi = karsilastirma_df.loc[en_iyi_model_index, "Model"]
    print("\nEn iyi model:", en_iyi_model_adi)
else:
    print("Karşılaştırılabilecek başarılı model bulunamadı.")
if sonuc_1 is not None and sonuc_2 is not None:
    if sonuc_1["RMSE"] <= sonuc_2["RMSE"]:
        best_model = model_1
    else:
        best_model = model_2

elif sonuc_1 is not None:
    best_model = model_1

elif sonuc_2 is not None:
    best_model = model_2

else:
    raise ValueError("Başarılı bir ARIMA modeli bulunamadı.")
residuals = residual_analizi(best_model)
test_tahminleri = best_model.forecast(steps=len(test))

tahmin_karsilastirma = pd.DataFrame({
    "Gerçek Satış": test,
    "Tahmin Edilen Satış": test_tahminleri
})

tahmin_karsilastirma["Hata"] = (
    tahmin_karsilastirma["Gerçek Satış"] -
    tahmin_karsilastirma["Tahmin Edilen Satış"]
)

print("\nTest Dönemi Tahmin Karşılaştırması:")
print(tahmin_karsilastirma.round(2))
best_order = best_model.model.order

final_model = ARIMA(ts, order=best_order).fit()
print("Final model yakınsama durumu:", final_model.mle_retvals.get("converged"))

forecast = final_model.forecast(steps=4)
forecast_df = pd.DataFrame({
    "Tarih": forecast.index,
    "Tahmini Satış": forecast.values.round(2)
})
is_yorumu(forecast)
print("\nGelecek 4 Haftalık Satış Tahminleri:")
print(forecast_df.to_string(index=False))

plt.figure(figsize=(12, 5))

plt.plot(ts, label="Gerçek Satışlar", marker="o")
plt.plot(forecast, label="Tahmini Satışlar", marker="o")

plt.title("Gelecek 4 Haftalık Satış Tahmini")
plt.xlabel("Tarih")
plt.ylabel("Satış Miktarı")
plt.legend()
plt.grid()
plt.tight_layout()
plt.show()

seri_ozet = seri_ozeti(df)

for bilgi, deger in seri_ozet.items():
    print(f"{bilgi}: {deger}")
df = trend_yorumla(df)
fark_serisi = fark_al(train)

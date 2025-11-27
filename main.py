import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
from sklearn.preprocessing import MinMaxScaler
from sklearn.preprocessing import LabelEncoder
import matplotlib.pyplot as plt

CSV_FILE = "regular_season_totals_2010_2024.csv"

WINDOW = 10            # длина окна (так как теперь есть много признаков)
EPOCHS = 220
BATCH_SIZE = 16
FUTURE_STEPS = 5


# ============================================================
# 1. ЗАГРУЗКА CSV
# ============================================================

df = pd.read_csv(CSV_FILE)
df["GAME_DATE"] = pd.to_datetime(df["GAME_DATE"])

# Используем только нужные колонки
df = df[[
    "GAME_DATE", "TEAM_ID", "TEAM_NAME", "MATCHUP", "PTS"
]].copy()


# ============================================================
# 2. ОПРЕДЕЛЕНИЕ ДОМА/ГОСТЕЙ + СОПЕРНИК
# ============================================================

def parse_matchup(row):
    txt = row["MATCHUP"]
    
    if "vs." in txt:
        home = 1
        team, opp = txt.split(" vs. ")
    else:
        home = 0
        team, opp = txt.split(" @ ")

    return home, opp

df["HOME"], df["OPPONENT"] = zip(*df.apply(parse_matchup, axis=1))

# кодируем соперников (числовой ID)
le = LabelEncoder()
df["OPP_ID"] = le.fit_transform(df["OPPONENT"])


# ============================================================
# 3. ДНИ ОТДЫХА
# ============================================================

df = df.sort_values(["TEAM_NAME", "GAME_DATE"])
df["REST_DAYS"] = df.groupby("TEAM_NAME")["GAME_DATE"].diff().dt.days
df["REST_DAYS"] = df["REST_DAYS"].fillna(2)   # первая игра – считаем отдых 2 дня


# ============================================================
# 4. СКОЛЬЗЯЩИЕ СРЕДНИЕ ОЧКОВ
# ============================================================

df["AVG_LAST_3"] = df.groupby("TEAM_NAME")["PTS"].rolling(3).mean().reset_index(0, drop=True)
df["AVG_LAST_5"] = df.groupby("TEAM_NAME")["PTS"].rolling(5).mean().reset_index(0, drop=True)
df["AVG_LAST_10"] = df.groupby("TEAM_NAME")["PTS"].rolling(10).mean().reset_index(0, drop=True)

df = df.dropna()  # убираем первые строки, где нет скользящих средних


# ============================================================
# 5. ВЫБОР КОМАНДЫ В ТЕРМИНАЛЕ
# ============================================================

teams = sorted(df["TEAM_NAME"].unique())

print("\n=== СПИСОК КОМАНД ===")
for i, t in enumerate(teams):
    print(f"{i+1}. {t}")

choice = int(input("\nВведите номер команды: ")) - 1
team_name = teams[choice]

df_team = df[df["TEAM_NAME"] == team_name].copy()
df_team = df_team.sort_values("GAME_DATE")

print("\nВы выбрали:", team_name)
print("Матчей найдено:", len(df_team))


# ============================================================
# 6. ФОРМИРУЕМ МАТРИЦУ ПРИЗНАКОВ
# ============================================================

features = [
    "PTS", "HOME", "OPP_ID", "REST_DAYS",
    "AVG_LAST_3", "AVG_LAST_5", "AVG_LAST_10"
]

data = df_team[features].values.astype("float32")

# нормализация
scaler = MinMaxScaler()
data_scaled = scaler.fit_transform(data)

X, y = [], []
for i in range(len(data_scaled) - WINDOW):
    X.append(data_scaled[i:i+WINDOW])
    y.append(data_scaled[i+WINDOW][0])   # прогнозируем PTS

X, y = np.array(X), np.array(y).reshape(-1, 1)


# ============================================================
# 7. TRAIN/TEST SPLIT
# ============================================================

test_size = min(20, len(X) // 4)
X_train, X_test = X[:-test_size], X[-test_size:]
y_train, y_test = y[:-test_size], y[-test_size:]


# ============================================================
# 8. LSTM МОДЕЛЬ
# ============================================================

USE_TWO_LAYER = True   # False = однослойная, True = двухслойная

if not USE_TWO_LAYER:
    # ----- Однослойная LSTM -----
    print("\nАрхитектура: ОДНОСЛОЙНАЯ LSTM")
    model = Sequential([
        LSTM(64, input_shape=(WINDOW, X.shape[2]), return_sequences=False),
        Dense(32, activation="relu"),
        Dense(1)
    ])
else:
    # ----- Двухслойная LSTM -----
    print("\nАрхитектура: ДВУХСЛОЙНАЯ LSTM")
    model = Sequential([
        LSTM(64, input_shape=(WINDOW, X.shape[2]), return_sequences=True),
        LSTM(32, return_sequences=False),
        Dense(32, activation="relu"),
        Dense(1)
    ])

model.compile(loss="mse", optimizer="adam")


history = model.fit(
    X_train, y_train,
    validation_data=(X_test, y_test),
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    verbose=1
)


# ============================================================
# 9. ОЦЕНКА
# ============================================================

pred_scaled = model.predict(X_test)
pred_real = scaler.inverse_transform(
    np.hstack([pred_scaled, np.zeros((len(pred_scaled), data.shape[1]-1))])
)[:, 0]

y_test_real = scaler.inverse_transform(
    np.hstack([y_test, np.zeros((len(y_test), data.shape[1]-1))])
)[:, 0]

mae = np.mean(np.abs(pred_real - y_test_real))
rmse = np.sqrt(np.mean((pred_real - y_test_real)**2))

print("\n=== ОЦЕНКА МОДЕЛИ ===")
print(f"MAE:  {mae:.2f}")
print(f"RMSE: {rmse:.2f}")


# ============================================================
# 10. ПРОГНОЗ НА N БУДУЩИХ ИГР
# ============================================================

future = data_scaled.copy()
future_preds_scaled = []

for _ in range(FUTURE_STEPS):
    x = future[-WINDOW:].reshape(1, WINDOW, data.shape[1])
    y_hat = model.predict(x, verbose=0)[0][0]
    future_preds_scaled.append(y_hat)

    # расширяем историю (PTS в первую колонку, остальные нули)
    empty = np.zeros(data.shape[1])
    empty[0] = y_hat
    future = np.vstack([future, empty])

# переводим обратно в реальные очки
future_real = scaler.inverse_transform(
    np.hstack([np.array(future_preds_scaled).reshape(-1, 1),
               np.zeros((FUTURE_STEPS, data.shape[1]-1))])
)[:, 0]

print(f"\n=== ПРОГНОЗ ОЧКОВ ({team_name}) ===")
for i, val in enumerate(future_real, 1):
    print(f"Матч +{i}: ~{val:.1f} очков")


# ============================================================
# 11. ГРАФИКИ
# ============================================================

plt.figure(figsize=(7,4))
plt.plot(history.history["loss"], label="train")
plt.plot(history.history["val_loss"], label="test")
plt.title("Обучение LSTM")
plt.xlabel("Epoch")
plt.ylabel("MSE")
plt.legend()
plt.grid()

plt.figure(figsize=(7,4))
plt.plot(y_test_real, label="Real")
plt.plot(pred_real, label="Predicted")
plt.title(f"Последние {len(y_test_real)} матчей ({team_name})")
plt.xlabel("Окно")
plt.ylabel("Очки")
plt.legend()
plt.grid()

plt.show()

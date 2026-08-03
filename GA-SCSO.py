import numpy as np
np.random.seed(42) # Set random seed for reproducibility
import pandas as pd

from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import MinMaxScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.impute import SimpleImputer
import warnings
import matplotlib.pyplot as plt
from sklearn.metrics import fbeta_score


# Load Data & Parameters

data = pd.read_csv(r'D:\GA\breast_cancer_normalized.csv')
dclass = data.iloc[:, -1].values
dtrain = data.iloc[:, :-1].values

pop = 30
n_iter = 800
pc = 0.9
pm = 0.05
mutation_scale = 0.10
early_stop = 30
fold = 10


# Normalize Functions

def min_max_table(df: pd.DataFrame) -> pd.DataFrame:
    return df.agg(["min", "max"]).T

def normalize(df: pd.DataFrame, mm: pd.DataFrame) -> pd.DataFrame:
    arr = df.values.copy().astype(float)
    mm_arr = mm.values
    n_feat = arr.shape[1] - 1

    for j in range(n_feat):
        lo = mm_arr[j, 0]
        hi = mm_arr[j, 1]

        if hi - lo > 0:
            arr[:, j] = (arr[:, j] - lo) / (hi - lo)
        else:
            arr[:, j] = 0.0
    return pd.DataFrame(arr, columns=df.columns)

mm = min_max_table(data)
data = normalize(data, mm)


# Cross Validation

def cross_Validation(data, n_split):
    data_frame = data.copy()
    header_class = data_frame.columns[-1]

    class_0 = data_frame[data_frame[header_class] == 0].reset_index(drop=True)
    class_1 = data_frame[data_frame[header_class] == 1].reset_index(drop=True)

    Fold_size_0 = len(class_0) // n_split
    Fold_size_1 = len(class_1) // n_split

    train_Fold = np.empty(n_split, dtype=object)
    test_Fold = np.empty(n_split, dtype=object)

    for i in range(n_split):
        idx_start_0 = i * Fold_size_0
        idx_end_0 = (i + 1) * Fold_size_0
        idx_start_1 = i * Fold_size_1
        idx_end_1 = (i + 1) * Fold_size_1

        if i == n_split - 1:
            idx_end_0 = len(class_0)
            idx_end_1 = len(class_1)

        data_test_0 = class_0.iloc[idx_start_0:idx_end_0]
        data_test_1 = class_1.iloc[idx_start_1:idx_end_1]

        data_train_0 = class_0.drop(class_0.index[idx_start_0:idx_end_0])
        data_train_1 = class_1.drop(class_1.index[idx_start_1:idx_end_1])

        train_Fold[i] = pd.concat([data_train_0, data_train_1], ignore_index=True).to_numpy()
        test_Fold[i] = pd.concat([data_test_0, data_test_1], ignore_index=True).to_numpy()

    return train_Fold, test_Fold

trainf, testf = cross_Validation(data, fold)



# GA-SCSO Helper Functions

def initailPop(X_train, y_train, popsize):
    classes = np.unique(y_train)
    # หา centroid ของแต่ละ class
    class_mean = np.array([X_train[y_train == c].mean(axis=0) for c in classes])
    population = np.empty(popsize, dtype=object)

    for i in range(popsize):
        noise = np.random.normal(0, mutation_scale, class_mean.shape)
        individual = class_mean + noise
        individual = np.clip(individual, 0, 1)
        population[i] = individual
    return population


def fit(X_train, y_train, popn):
    performance = []

    for index, individual in enumerate(popn):
        correct = 0

        for i in range(len(X_train)):
            dataModel = np.tile(X_train[i], (2, 1))
            distance = np.linalg.norm(individual - dataModel, axis=1)
            predict = np.argmin(distance)

            if predict == y_train[i]:
                correct += 1
        accuracy = correct / len(X_train)
        performance.append((index, accuracy))

    return np.array(performance)


def roulette_Wheel(performance):
    total_fit = np.sum(performance[:, 1])
    probability = performance[:, 1] / total_fit
    interval = []
    start = 0

    for p in probability:
        end = start + p
        interval.append((start, end))
        start = end

    return np.array(interval)


def Select_Parent(roulette, population):
    n_parent = len(population) // 2
    parents = np.empty((n_parent, 2), dtype=object)

    for i in range(n_parent):
        rand_father = np.random.rand()
        rand_mother = np.random.rand()

        for j, (start, end) in enumerate(roulette):
            if start <= rand_father < end:
                parents[i, 0] = population[j]
                break

        for j, (start, end) in enumerate(roulette):
            if start <= rand_mother < end:
                parents[i, 1] = population[j]
                break

    return parents


def Cross_Over(parents):
    n_parent = len(parents)
    children1 = np.empty(n_parent, dtype=object)
    children2 = np.empty(n_parent, dtype=object)

    for i in range(n_parent):
        father = parents[i, 0]
        mother = parents[i, 1]
        point = np.random.randint(1, father.shape[1])

        if np.random.rand() <= pc:
            child1 = np.concatenate((father[:, :point], mother[:, point:]), axis=1)
            child2 = np.concatenate((mother[:, :point], father[:, point:]), axis=1)
        else:
            child1 = father.copy()
            child2 = mother.copy()

        children1[i] = child1
        children2[i] = child2

    return np.concatenate((children1, children2))


def Mutation(children):
    mutated = np.empty(len(children), dtype=object)

    for i, child in enumerate(children):
        child = child.copy()
        mask = np.random.rand(*child.shape) < pm
        noise = np.random.normal(0, mutation_scale, child.shape)

        child[mask] += noise[mask]
        child = np.clip(child, 0, 1)
        mutated[i] = child

    return mutated


def SCSO_Attacking(children, global_best, t, max_iter):
    new_children = np.empty(len(children), dtype=object)
    R = 2 - (2 * t / max_iter)
    angles = np.deg2rad([0, 45, 90, 135, 180, 225, 270, 315])

    for i in range(len(children)):
        child = children[i].copy()
        r = R * np.random.rand()
        theta = np.random.choice(angles)

        if abs(r) <= 1:
            distance = np.abs(global_best - child)
            new_child = global_best - r * distance * np.cos(theta)
        else:
            rand_idx = np.random.randint(len(children))
            random_child = children[rand_idx]
            distance = np.abs(random_child - child)
            new_child = random_child - r * distance * np.cos(theta)

        new_child = np.clip(new_child, 0, 1)
        new_children[i] = new_child

    return new_children


def replacement(population, children, X_train, y_train):
    combined = np.concatenate((population, children), axis=0)
    performance = fit(X_train, y_train, combined)
    sort_index = np.argsort(-performance[:, 1])
    best_index = sort_index[:len(population)]
    new_population = combined[best_index]

    return new_population



# Main GA-SCSO Optimization Loop

def run_GA_SCSO(X_train, y_train):

    # Split Train / Validation
    n = len(X_train)
    n_val = max(2, int(0.20 * n))
    idx = np.random.permutation(n)

    val_idx = idx[:n_val]
    fit_idx = idx[n_val:]

    X_fit = X_train[fit_idx]
    y_fit = y_train[fit_idx]

    X_val = X_train[val_idx]
    y_val = y_train[val_idx]

    # Initialize Population
    population = initailPop(X_fit, y_fit, pop)
    best_fitness = -np.inf
    global_best = None
    history = []
    previous_best = -np.inf
    no_improve = 0

    # Main Loop
    for g in range(n_iter):
        # Fitness (Validation Set)
        performance = fit(X_val, y_val, population)
        best_idx = np.argmax(performance[:, 1])
        current_best = performance[best_idx, 1]

        if current_best > best_fitness:
            best_fitness = current_best
            global_best = population[int(best_idx)].copy()
        history.append(best_fitness)

        # Early Stopping
        if best_fitness > previous_best:
            previous_best = best_fitness
            no_improve = 0
        else:
            no_improve += 1

        if no_improve >= early_stop:
            print(f"Early stopping at generation {g}")
            break

        # Selection
        roulette = roulette_Wheel(performance)
        parents = Select_Parent(roulette, population)

        # Crossover
        children = Cross_Over(parents)

        # Mutation
        children = Mutation(children)

        # SCSO
        children = SCSO_Attacking(children, global_best, g, n_iter)

        # Replacement
        population = replacement(population, children, X_val, y_val)

    return population, global_best, history



# Evaluation & Summary Functions

def predict(individual, X):
    predictions = []
    for i in range(len(X)):
        dataModel = np.tile(X[i], (2, 1))
        distance = np.linalg.norm(individual - dataModel, axis=1)
        predictions.append(np.argmin(distance))
    return np.array(predictions)


def summary(results_list):
    columns = ["Train Accuracy", "Test Accuracy", "Precision", "Recall", "F1-score"]
    df = pd.DataFrame(results_list, columns=columns)

    # แทรกคอลัมน์ Fold (1 ถึง N)
    df.insert(0, "Fold", [f"Fold {i}" for i in range(1, len(df) + 1)])

    # คำนวณค่าเฉลี่ย (Average) และส่วนเบี่ยงเบนมาตรฐาน (SD)
    avg_row = ["Average"] + df.iloc[:, 1:].mean().tolist()
    sd_row = ["SD"] + df.iloc[:, 1:].std(ddof=0).tolist()

    # เพิ่มแถว Average และ SD ท้ายตาราง
    df.loc[len(df)] = avg_row
    df.loc[len(df)] = sd_row

    return df


# 10-Fold Evaluation

results = []
all_history = []

for f in range(fold):
    print(f"\n========== Fold {f+1} ==========")
    X_train = trainf[f][:, :-1]
    y_train = trainf[f][:, -1]
    X_test = testf[f][:, :-1]
    y_test = testf[f][:, -1]

    # Train GA-SCSO
    population, global_best, history = run_GA_SCSO(X_train, y_train)
    all_history.append(history)

    # Predict
    y_pred_train = predict(global_best, X_train)
    y_pred_test = predict(global_best, X_test)

    # Metrics
    train_acc = accuracy_score(y_train, y_pred_train)
    test_acc = accuracy_score(y_test, y_pred_test)
    precision = precision_score(y_test, y_pred_test, zero_division=0)
    recall = recall_score(y_test, y_pred_test, zero_division=0)
    f1 = f1_score(y_test, y_pred_test, zero_division=0)

    print("Train Accuracy :", train_acc)
    print("Test Accuracy  :", test_acc)
    print("Precision      :", precision)
    print("Recall         :", recall)
    print("F1-score       :", f1)

    results.append([train_acc, test_acc, precision, recall, f1])


# Display Summary Table & Save Output
result_df = summary(results)

print("\n GA-SCSO Performance Summary ")
print(result_df)
result_df.to_csv("GA_SCSO_Result.csv", index=False)

# Save summary table image
plt.figure(figsize=(12, 4))
plt.axis('off')
tbl = plt.table(
    cellText=result_df.values,
    colLabels=result_df.columns,
    loc='center',
    cellLoc='center'
)
tbl.auto_set_font_size(False)
tbl.set_fontsize(8)
tbl.scale(1, 1.5)
plt.title("GA-SCSO Performance Summary", pad=20)
plt.savefig("GA_SCSO_Summary_Table.png", bbox_inches='tight')
plt.close()

# Save accuracy plot
plt.figure(figsize=(8, 5))
fold_only_df = result_df.iloc[:-2]
plt.plot(fold_only_df["Fold"], fold_only_df["Test Accuracy"], marker="o", label="Test Accuracy")
plt.plot(fold_only_df["Fold"], fold_only_df["Train Accuracy"], marker="s", label="Train Accuracy")
plt.xlabel("Fold")
plt.ylabel("Accuracy")
plt.title("GA-SCSO Accuracy per Fold")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.savefig("GA_SCSO_Accuracy.png", bbox_inches='tight')
plt.show()
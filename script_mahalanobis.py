import os
import csv
import ast
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import chi2

cols = [
    "token",
    "layer2_emb",
    "layer8_emb",
    "layerlast_emb"]

def calculateMahalanobis(data, y=None, cov=None):

    data = np.asarray(data, dtype=float)

    if y is None:
        y = data

    y = np.asarray(y, dtype=float)

    # Mean vector
    mu = np.mean(data, axis=0)

    # Center observations
    y_mu = y - mu

    # Covariance matrix
    if cov is None:
        cov = np.cov(data, rowvar=False)

    # Pseudo-inverse for numerical stability
    inv_covmat = np.linalg.pinv(cov)

    # Squared Mahalanobis distance
    left = np.dot(y_mu, inv_covmat)

    distance = np.sum(left * y_mu, axis=1)

    # Chi-square threshold (95%)
    d = data.shape[1]

    threshold = chi2.ppf(0.95, df=d)

    outliers = distance > threshold

    return distance, outliers


def concat_files(emb_folder, output_concat):

    os.makedirs(output_concat, exist_ok=True)

    files = [
        f for f in os.listdir(emb_folder)
        if f.endswith(".csv")]

    # Identify unique stories
    story_numbers = set()

    for file in files:
        story_nbr = file.split("_")[1]
        story_numbers.add(story_nbr)

    # Process each story once
    for story_nbr in sorted(story_numbers):

        current_story = []

        for file in files:

            if f"_{story_nbr}_" in file:

                df = pd.read_csv(
                    os.path.join(emb_folder, file))

                current_story.append(df)

        if not current_story:
            continue

        current_story = pd.concat(
            current_story,
            ignore_index=True)

        outfile = os.path.join(
            output_concat,
            f"story_{story_nbr}.csv")

        current_story.to_csv(outfile, index=False)

        print(f"Story {story_nbr} concatenated")

def process_embeddings(emb_folder, dataframe):

    os.makedirs(dataframe, exist_ok=True)

    for file in os.listdir(emb_folder):

        if not file.endswith(".csv"):
            continue

        story = os.path.join(emb_folder, file)

        story_nbr = os.path.splitext(file)[0].split("_")[1]

        story_df = pd.read_csv(story)

        current_story = story_df[cols].copy()

        print(f"\nProcessing story {story_nbr}")

        # --------------------------------
        # Layer 2
        # --------------------------------

        data = np.vstack(
            current_story["layer2_emb"].apply(
                lambda x: np.fromstring(
                    x.strip("[]"),
                    sep=" ")).values)

        dist, outlier = calculateMahalanobis(data)

        current_story["Mahalanobis_dist_2"] = dist
        current_story["outlier_2"] = outlier

        # --------------------------------
        # Layer 8
        # --------------------------------

        data = np.vstack(
            current_story["layer8_emb"].apply(
                lambda x: np.fromstring(
                    x.strip("[]"),
                    sep=" ")).values)

        dist, outlier = calculateMahalanobis(data)

        current_story["Mahalanobis_dist_8"] = dist
        current_story["outlier_8"] = outlier

        # --------------------------------
        # Last layer (24)
        # --------------------------------

        data = np.vstack(
            current_story["layerlast_emb"].apply(
                lambda x: np.fromstring(
                    x.strip("[]"),
                    sep=" ")).values)

        dist, outlier = calculateMahalanobis(data)

        current_story["Mahalanobis_dist_24"] = dist
        current_story["outlier_24"] = outlier

        # --------------------------------
        # Save results
        # --------------------------------

        output = os.path.join(
            dataframe,
            f"df_mahal_{story_nbr}.csv")

        current_story.to_csv(output, index=False)

        print(f"Story {story_nbr} saved")

def misaligned_outliers(dataframe, dict_path):

    cols_out = [
        "token",
        "outlier_2",
        "outlier_8",
        "outlier_24"]

    outliers_layer2 = []
    outliers_layer8 = []
    outliers_layer24 = []

    all_pieces = []

    mis_out2 = []
    mis_out8 = []
    mis_out24 = []

    # --------------------------------
    # Extract Mahalanobis outliers
    # --------------------------------

    for file in os.listdir(dataframe):

        if not file.endswith(".csv"):
            continue

        story_df = pd.read_csv(
            os.path.join(dataframe, file)        )

        if not set(cols_out).issubset(story_df.columns):
            continue

        toks_out = story_df[cols_out]

        for _, row in toks_out.iterrows():

            if row["outlier_2"]:
                outliers_layer2.append(row["token"])

            if row["outlier_8"]:
                outliers_layer8.append(row["token"])

            if row["outlier_24"]:
                outliers_layer24.append(row["token"])

    # --------------------------------
    # Read misalignment dictionaries
    # --------------------------------

    for csv_file in Path(dict_path).glob("*.csv"):

        with open(
            csv_file,
            newline="",
            encoding="utf-8"
        ) as f:

            reader = csv.reader(f)

            for token, pos, pieces_str in reader:

                pieces = ast.literal_eval(pieces_str)

                all_pieces.append(pieces)

    # --------------------------------
    # Find overlapping tokens
    # --------------------------------

    for piece in all_pieces:

        if piece in outliers_layer2:
            mis_out2.append(piece)

        if piece in outliers_layer8:
            mis_out8.append(piece)

        if piece in outliers_layer24:
            mis_out24.append(piece)

    return mis_out2, mis_out8, mis_out24

# --------------------------------
# Concatenate GPT-2 and BERT
# --------------------------------

concat_files(
    folder_story_embeddings_GPT2,
    concat_gpt)

concat_files(
    folder_story_embeddings_BERT,
    concat_bert)

# --------------------------------
# Process GPT-2 embeddings
# --------------------------------

process_embeddings(
    concat_gpt,
    dataframe_gpt)

# --------------------------------
# Process BERT embeddings
# --------------------------------

process_embeddings(
    concat_bert,
    dataframe_bert)

# --------------------------------
# Extract misaligned outliers
# --------------------------------

misaligned_gpt = misaligned_outliers(
    dataframe_gpt,
    odds_gpt_pca_dict)

misaligned_bert = misaligned_outliers(
    dataframe_bert,
    odds_bert_pca_dict)

# --------------------------------
# Display results
# --------------------------------

print("GPT-2 misaligned outliers:")
print("Layer 2:", len(misaligned_gpt[0]))
print("Layer 8:", len(misaligned_gpt[1]))
print("Layer 24:", len(misaligned_gpt[2]))

print("\nBERT misaligned outliers:")
print("Layer 2:", len(misaligned_bert[0]))
print("Layer 8:", len(misaligned_bert[1]))
print("Layer 24:", len(misaligned_bert[2]))

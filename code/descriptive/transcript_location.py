""""
Developers: Katie Keith 
Assistance from Claude Code, Cursor 

This script produces Figure 3 which has the description 
"Opinions are expressed later in transcripts."
"""
import pandas as pd 
import numpy as np 
import matplotlib.pyplot as plt
from pprint import pprint
import math
from collections import Counter
from convokit import Corpus, download

AXES_FONT_SIZE = 18
LABEL_SIZE = 16
LINEWIDTH = 1.75
OPACITY = 0.25
BG_COLOR ="#eaeaf2"
BAR_WIDTH = 0.2  # consistent narrow bar width

def get_decile(utt_num: int, total_utts: int) -> int:
    """
    Given an utterance number (1-based) and the total number of utterances,
    return the decile (1–10) that this utterance falls into.
    
    Example: if total_utts=100, utt_num=25 → decile 3
    """
    if utt_num < 1 or utt_num > total_utts:
        raise ValueError("utt_num must be between 1 and total_utts (inclusive).")

    # Compute percentile position
    frac = utt_num / total_utts

    # Map to decile (1–10)
    decile = math.ceil(frac * 10)
    return decile

def lookup_convid2num_utts(corpus): 
    # Number of utterances in each "conversation" (here, this is a transcript)
    convid2num_utts = {}
    for conv_id, conv_obj in corpus.conversations.items(): 
        #This is how you can see the attributes in the object: 
        #print(conv_obj.__dict__)
        num_utts = len(conv_obj._utterance_ids)
        convid2num_utts[conv_id] = num_utts
    return convid2num_utts 

def make_decile_column(df, convid2num_utts): 
    """
    For each instance in Op-Fed, adds the decile of the transcript the instance exists in 
    """
    decile_column = []
    for i, row in df.iterrows(): 
        uid = row.unique_id
        splits = uid.split('_')
        convo_id = splits[0]
        utt_id = splits[1]
        decile = get_decile(int(utt_id), convid2num_utts[convo_id])
        decile_column.append(decile)
    df["decile"] = decile_column
    return df 

def bin_deciles(df_w_decile): 
    yes_decile2count = Counter()
    no_decile2count = Counter()
    for i, row in df_w_decile.iterrows():
        row_dict = row.to_dict()
        if row_dict['1_opinion'] == 'yes': 
            yes_decile2count[row_dict['decile']] += 1
        elif row_dict['1_opinion'] == 'no':
            no_decile2count[row_dict['decile']] += 1
    return yes_decile2count, no_decile2count

def make_plot(yes_decile2count, no_decile2count): 
    x_vals = sorted(yes_decile2count.keys())
    assert x_vals == sorted(no_decile2count.keys())
    y_vals_yes = [yes_decile2count[x] for x in x_vals]
    y_vals_no = [no_decile2count[x] for x in x_vals]

    x_pos = np.arange(len(x_vals))

    fig = plt.figure(figsize=(15, 6))
    ax = fig.add_axes([0.1, 0.1, 0.75, 0.8])

    ax.plot(x_pos, y_vals_yes, label='Opinion=Yes', color="#5B8DB8", marker='o', linewidth=LINEWIDTH)
    ax.plot(x_pos, y_vals_no, label='Opinion=No', color="#EA6A47", marker='o', linewidth=LINEWIDTH)

    ax.set_xticks(x_pos)
    ax.set_xticklabels([f"{int(v*10)}%" for v in x_vals], fontsize=LABEL_SIZE, rotation=0)
    ax.set_xlim(-0.25, 9.25)

    ax.set_xlabel("Location in Transcript (Decile)", fontsize=AXES_FONT_SIZE, labelpad=10)
    ax.set_ylabel("Number of Instances", fontsize=AXES_FONT_SIZE, labelpad=10)
    ax.tick_params(axis='y', labelsize=LABEL_SIZE)
    ax.set_ylim(20, max(y_vals_yes + y_vals_no) + 23)

    # Legend formatting
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(
        loc='upper right',
        fontsize=LABEL_SIZE,
        frameon=True
    )

    plt.subplots_adjust(left=0.1, right=0.75, top=0.9, bottom=0.1)
    path_name = "./stance_location.png"
    plt.savefig(path_name, dpi=300, bbox_inches='tight')
    print("Figure saved to->", path_name)

def go(): 
    corpus = Corpus(filename=download("fomc-corpus"))
    convid2num_utts = lookup_convid2num_utts(corpus)

    df = pd.read_csv('../../data/opfed_v1.csv')
    df_w_decile = make_decile_column(df.copy(), convid2num_utts)

    yes_decile2count, no_decile2count = bin_deciles(df_w_decile)
    make_plot(yes_decile2count, no_decile2count)

if __name__ == "__main__":
    go()
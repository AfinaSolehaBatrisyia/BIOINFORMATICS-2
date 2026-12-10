import streamlit as st
import pandas as pd
from Bio import Entrez
from Bio import SeqIO
from Bio.SeqUtils.ProtParam import ProteinAnalysis


# PAGE CONFIGURATION

st.set_page_config(page_title="Bioinformatics Lab - Afina", layout="wide")


if "lab1_seq" not in st.session_state:
    st.session_state["lab1_seq"] = "GATTACA"



# LAB 1 FUNCTIONS (Biopython Retrieval)

def retrieve_data(id):
    Entrez.email = "afinasolehabatrisyia@graduate.utm.my"
    try:
        handle = Entrez.efetch(db='protein', id=id.strip(), rettype='fasta', retmode='text')
        record = SeqIO.read(handle, 'fasta')
        handle.close()
        return record
    except Exception:
        return None


def get_basic_analysis(sequence):
    seq_analysis = ProteinAnalysis(sequence)
    analysis_outcome = {
        "length": len(sequence),
        "aa_composition": seq_analysis.count_amino_acids(),
        "molecular_weight": seq_analysis.molecular_weight(),
        "isoelectric_point": seq_analysis.isoelectric_point()
    }
    return analysis_outcome



# LAB 2 FUNCTIONS (Pure Python Alignment)

def needleman_wunsch(seq1, seq2, match_score, mismatch_score, gap_penalty):
    """Global Alignment from scratch without external alignment libraries."""
    n = len(seq1)
    m = len(seq2)

    
    score_matrix = [[0 for _ in range(m + 1)] for _ in range(n + 1)]
    pointer_matrix = [[None for _ in range(m + 1)] for _ in range(n + 1)]

    
    for i in range(1, n + 1):
        score_matrix[i][0] = i * gap_penalty
        pointer_matrix[i][0] = "UP"
    for j in range(1, m + 1):
        score_matrix[0][j] = j * gap_penalty
        pointer_matrix[0][j] = "LEFT"

  
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            diag = score_matrix[i - 1][j - 1] + (match_score if seq1[i - 1] == seq2[j - 1] else mismatch_score)
            up = score_matrix[i - 1][j] + gap_penalty
            left = score_matrix[i][j - 1] + gap_penalty

            max_score = max(diag, up, left)
            score_matrix[i][j] = max_score

            if max_score == diag:
                pointer_matrix[i][j] = "DIAG"
            elif max_score == up:
                pointer_matrix[i][j] = "UP"
            else:
                pointer_matrix[i][j] = "LEFT"

    
    align1, align2, match_line = "", "", ""
    i, j = n, m
    backtrace_coords = [(i, j)]

    while i > 0 or j > 0:
        direction = pointer_matrix[i][j]
        if direction == "DIAG":
            align1 = seq1[i - 1] + align1
            align2 = seq2[j - 1] + align2
            match_line = ("|" if seq1[i - 1] == seq2[j - 1] else ".") + match_line
            i -= 1
            j -= 1
        elif direction == "UP":
            align1 = seq1[i - 1] + align1
            align2 = "-" + align2
            match_line = " " + match_line
            i -= 1
        elif direction == "LEFT":
            align1 = "-" + align1
            align2 = seq2[j - 1] + align2
            match_line = " " + match_line
            j -= 1
        backtrace_coords.append((i, j))

    final_score = score_matrix[n][m]
    return final_score, align1, match_line, align2, score_matrix, backtrace_coords


def smith_waterman(seq1, seq2, match_score, mismatch_score, gap_penalty):
    """Local Alignment from scratch without external alignment libraries."""
    n = len(seq1)
    m = len(seq2)

   
    score_matrix = [[0 for _ in range(m + 1)] for _ in range(n + 1)]
    pointer_matrix = [[None for _ in range(m + 1)] for _ in range(n + 1)]

    max_score = 0
    max_pos = (0, 0)

  
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            diag = score_matrix[i - 1][j - 1] + (match_score if seq1[i - 1] == seq2[j - 1] else mismatch_score)
            up = score_matrix[i - 1][j] + gap_penalty
            left = score_matrix[i][j - 1] + gap_penalty

            cell_score = max(0, diag, up, left)
            score_matrix[i][j] = cell_score

            if cell_score == 0:
                pointer_matrix[i][j] = None
            elif cell_score == diag:
                pointer_matrix[i][j] = "DIAG"
            elif cell_score == up:
                pointer_matrix[i][j] = "UP"
            else:
                pointer_matrix[i][j] = "LEFT"

           
            if cell_score >= max_score:
                max_score = cell_score
                max_pos = (i, j)

    
    align1, align2, match_line = "", "", ""
    i, j = max_pos
    backtrace_coords = [(i, j)] if max_score > 0 else []

    while i > 0 and j > 0 and score_matrix[i][j] > 0:
        direction = pointer_matrix[i][j]
        if direction == "DIAG":
            align1 = seq1[i - 1] + align1
            align2 = seq2[j - 1] + align2
            match_line = ("|" if seq1[i - 1] == seq2[j - 1] else ".") + match_line
            i -= 1
            j -= 1
        elif direction == "UP":
            align1 = seq1[i - 1] + align1
            align2 = "-" + align2
            match_line = " " + match_line
            i -= 1
        elif direction == "LEFT":
            align1 = "-" + align1
            align2 = seq2[j - 1] + align2
            match_line = " " + match_line
            j -= 1
        backtrace_coords.append((i, j))

    return max_score, align1, match_line, align2, score_matrix, backtrace_coords


def render_highlighted_matrix(score_matrix, seq1, seq2, backtrace_coords):
    """Creates a styled Pandas DataFrame highlighting the backtrace path."""
    
    row_labels = ["- (0)"] + [f"{char} ({idx + 1})" for idx, char in enumerate(seq1)]
    col_labels = ["- (0)"] + [f"{char} ({idx + 1})" for idx, char in enumerate(seq2)]

    df = pd.DataFrame(score_matrix, index=row_labels, columns=col_labels)
    backtrace_set = set(backtrace_coords)

    def highlight_path(data):
        styles = pd.DataFrame("", index=data.index, columns=data.columns)
        for r_idx in range(len(row_labels)):
            for c_idx in range(len(col_labels)):
                if (r_idx, c_idx) in backtrace_set:
                    if (r_idx, c_idx) == backtrace_coords[0]:
                        
                        styles.iloc[r_idx, c_idx] = "background-color: #2e7d32; color: white; font-weight: bold;"
                    else:
                        
                        styles.iloc[r_idx, c_idx] = "background-color: #a5d6a7; color: black; font-weight: bold;"
        return styles

    return df.style.apply(highlight_path, axis=None)



# SIDEBAR NAVIGATION
st.sidebar.title("Navigation")
st.sidebar.write("**Student:** AFINA SOLEHA BATRISYIA")
lab_choice = st.sidebar.radio(
    "Select Lab Module:",
    ["Lab 1: Protein Sequence Retrieval", "Lab 2: Pairwise Sequence Alignment"]
)



# MODULE 1: LAB 1
if lab_choice == "Lab 1: Protein Sequence Retrieval":
    st.title('Lab 1 - AFINA SOLEHA BATRISYIA')

    protein_id = st.text_input('Enter Uniprot ID', placeholder="e.g., P69905")
    retrieve = st.button('Retrieve')

    if retrieve:
        if protein_id.strip() != "":
            with st.spinner("Retrieving data..."):
                record = retrieve_data(protein_id)

            if record:
                st.success("Data retrieved successfully!")
                
                st.session_state["lab1_seq"] = str(record.seq)

                st.subheader("Header Information")
                st.write(f"**ID:** {record.id}")
                st.write(f"**Description:** {record.description}")

                st.subheader("Sequence")
                st.text_area("Protein Sequence String", str(record.seq), height=150)
                st.info("Tip: This sequence has been saved! Switch to **Lab 2** in the sidebar to align it.")

                analysis = get_basic_analysis(str(record.seq))

                st.subheader("Basic Sequence Analysis")
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric(label="Sequence Length", value=f"{analysis['length']} aa")
                with col2:
                    st.metric(label="Molecular Weight", value=f"{analysis['molecular_weight']:.2f} Da")
                with col3:
                    st.metric(label="Isoelectric Point (pI)", value=f"{analysis['isoelectric_point']:.2f}")

                st.subheader("Amino Acid Composition")
                st.bar_chart(analysis["aa_composition"])

            else:
                st.error(f"Could not retrieve record for UniProt ID: '{protein_id}'")
        else:
            st.warning('Please enter Uniprot ID')



# MODULE 2: LAB 2
elif lab_choice == "Lab 2: Pairwise Sequence Alignment":
    st.title("Lab 2 - Pairwise Sequence Alignment")
    st.markdown("Pure Python implementation of **Needleman-Wunsch (Global)** and **Smith-Waterman (Local)** alignment.")

    st.subheader("1. Alignment Configuration & Scoring Metric")
    col_algo, col_match, col_mismatch, col_gap = st.columns(4)

    with col_algo:
        alignment_type = st.selectbox(
            "Alignment Type",
            ["Global Alignment (Needleman-Wunsch)", "Local Alignment (Smith-Waterman)"]
        )
    with col_match:
        match_score = st.number_input("Match Score", value=1, step=1)
    with col_mismatch:
        mismatch_score = st.number_input("Mismatch Penalty", value=-1, step=1)
    with col_gap:
        gap_penalty = st.number_input("Gap Penalty", value=-2, step=1)

    st.subheader("2. Input Sequences")
    use_lab1 = st.checkbox("Load retrieved sequence from Lab 1 into Sequence 1")
    default_seq1 = st.session_state["lab1_seq"] if use_lab1 else "GCATGCG"

    col_s1, col_s2 = st.columns(2)
    with col_s1:
        seq1_input = st.text_area("Sequence 1 (Vertical Axis)", value=default_seq1, height=100).strip().upper()
    with col_s2:
        seq2_input = st.text_area("Sequence 2 (Horizontal Axis)", value="GATTACA", height=100).strip().upper()

    seq1 = "".join(seq1_input.split())
    seq2 = "".join(seq2_input.split())

    if st.button("Align Sequences", type="primary"):
        if not seq1 or not seq2:
            st.warning("Please enter both Sequence 1 and Sequence 2.")
        else:
            if "Global" in alignment_type:
                score, aln1, match_str, aln2, matrix, path = needleman_wunsch(
                    seq1, seq2, match_score, mismatch_score, gap_penalty
                )
            else:
                score, aln1, match_str, aln2, matrix, path = smith_waterman(
                    seq1, seq2, match_score, mismatch_score, gap_penalty
                )

            st.divider()
            st.subheader("3. Alignment Results")

            matches = match_str.count("|")
            identity = (matches / len(aln1) * 100) if len(aln1) > 0 else 0

            m1, m2, m3 = st.columns(3)
            m1.metric("Optimal Alignment Score", score)
            m2.metric("Alignment Length", len(aln1))
            m3.metric("Sequence Identity", f"{identity:.1f}%")

            st.markdown("**Aligned Sequences:** (`|` = Match, `.` = Mismatch, `-` = Gap)")
            if len(aln1) == 0:
                st.info("No positive local alignment found with the current scoring parameters.")
            else:
                alignment_display = f"Seq 1:  {aln1}\n        {match_str}\nSeq 2:  {aln2}"
                st.code(alignment_display, language="text")

            st.subheader("4. Scoring Matrix & Backtrace Path")
            st.caption("🟩 **Dark Green:** Backtrace Start (Max Score) | 🟩 **Light Green:** Backtrace Path")

            if len(seq1) > 100 or len(seq2) > 100:
                st.warning("Sequences are very long (>100 residues). Displaying large matrices may slow down your browser.")

            styled_matrix = render_highlighted_matrix(matrix, seq1, seq2, path)
            st.dataframe(styled_matrix, use_container_width=True)
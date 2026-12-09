import streamlit as st
from Bio import Entrez
from Bio import SeqIO
from Bio.SeqUtils.ProtParam import ProteinAnalysis

def retrieve_data(id):
    Entrez.email = "afinasolehabatrisyia@graduate.utm.my"
    try:
        handle = Entrez.efetch(db='protein', id=id.strip(), rettype='fasta', retmode='text')
        record = SeqIO.read(handle, 'fasta')
        handle.close()
        return record
    except Exception as e:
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


st.title('Lab 1 - AFINA SOLEHA BATRISYIA')

protein_id = st.text_input('Enter Uniprot ID')
retrieve = st.button('Retrieve')

if retrieve:
    if protein_id.strip() !="":
        with st.spinner("Retrieving data..."):
            record = retrieve_data(protein_id)

        if record:
            st.success("Data retrieved successfully!")

            st.subheader("Header Information")
            st.write(f"**ID:** {record.id}")
            st.write(f"**Description:** {record.description}")

            st.subheader("Sequence")
            st.text_area("Protein Sequence String", str(record.seq), height=150)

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





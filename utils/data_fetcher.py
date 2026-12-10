import os
import json
import time
import requests
import pandas as pd
from datetime import datetime


TARGET_TAXIDS = {
    "9606": "Human",
    "10090": "Mouse",
    "10116": "Rat",
    "9913": "Bovine",
    "9031": "Chicken",
    "8355": "African clawed frog",
    "7955": "Zebrafish",
    "7227": "Fruit fly"
}

DATA_DIR = "data"
os.makedirs(DATA_DIR, exist_ok=True)


def retrieve_ppi_string(target_protein: str, limit: int = 250) -> pd.DataFrame:
    """
    Task 1.1: Returns a pandas DataFrame of human interaction partners of
    target_protein in STRING with combined score >= 0.7, highest score first.
    """
    url = "https://string-db.org/api/json/interaction_partners"
    params = {
        "identifiers": target_protein,
        "species": 9606,
        "required_score": 700,
        "limit": limit,
        "caller_identity": "secb3103_afina_app"
    }
    response = requests.get(url, params=params, timeout=30)
    response.raise_for_status()
    time.sleep(1) 

    df = pd.DataFrame(response.json())
    if df.empty:
        return df

    df = df[df["score"] >= 0.7].sort_values(by="score", ascending=False).reset_index(drop=True)
    return df


def fetch_uniprot_family(gene_name: str) -> dict:
    """
    Helper for Task 1.2 & 1.3: Queries UniProt REST API for reviewed entries
    matching gene_name across the 8 target species.
    """
    tax_query = " OR ".join([f"taxonomy_id:{tid}" for tid in TARGET_TAXIDS.keys()])
    query = f"(gene_exact:{gene_name}) AND (reviewed:true) AND ({tax_query})"
    url = "https://rest.uniprot.org/uniprotkb/search"
    params = {
        "query": query,
        "format": "json",
        "size": 50,
        "fields": "accession,gene_primary,organism_id,organism_name,sequence"
    }
    response = requests.get(url, params=params, timeout=30)
    response.raise_for_status()
    time.sleep(0.5)

    family_seqs = {}
    for entry in response.json().get("results", []):
        tax_id = str(entry["organism"]["taxonId"])
        genes = entry.get("genes", [])
        primary_gene = genes[0].get("geneName", {}).get("value", "") if genes else ""

       
        if primary_gene.upper() == gene_name.upper() and tax_id in TARGET_TAXIDS:
            if tax_id not in family_seqs:
                family_seqs[tax_id] = {
                    "species": TARGET_TAXIDS[tax_id],
                    "accession": entry["primaryAccession"],
                    "sequence": entry["sequence"]["value"]
                }
    return family_seqs


def retrieve_network_string(protein_list: list[str]) -> pd.DataFrame:
    """
    Task 1.4: Retrieves all interactions among the 21 proteins from STRING
    with combined score >= 0.7.
    """
    url = "https://string-db.org/api/json/network"
    params = {
        "identifiers": "\r".join(protein_list),
        "species": 9606,
        "required_score": 700,
        "caller_identity": "secb3103_afina_app"
    }
    response = requests.get(url, params=params, timeout=30)
    response.raise_for_status()
    time.sleep(1)

    df = pd.DataFrame(response.json())
    if df.empty:
        return df

    
    df["pair"] = df.apply(
        lambda r: tuple(sorted([r["preferredName_A"], r["preferredName_B"]])), axis=1
    )
    df = df.drop_duplicates(subset=["pair"]).drop(columns=["pair"]).reset_index(drop=True)
    return df


def fetch_and_save_all(seed: str = "CASP3"):
    """
    Task 1.2 - 1.5: Executes full data collection for seed + 20 valid partners
    and saves everything to disk with the retrieval timestamp.
    """
    print(f"1. Fetching STRING interaction partners for {seed}...")
    partners_df = retrieve_ppi_string(seed, limit=250)
    print(f"   Found {len(partners_df)} candidate partners with score >= 0.7.")

    
    partners_df.to_csv(os.path.join(DATA_DIR, f"{seed}_raw_partners.csv"), index=False)

    valid_families = {}
    selected_proteins = []

    
    print(f"2. Retrieving UniProt family for seed {seed}...")
    seed_fam = fetch_uniprot_family(seed)
    valid_families[seed] = seed_fam
    selected_proteins.append(seed)
    print(f"   [1/21] {seed}: {len(seed_fam)} species found.")

    
    print("3. Filtering partners via UniProt (>=3 species, reviewed, human len <= 1000)...")
    for _, row in partners_df.iterrows():
        if len(selected_proteins) == 21:
            break

        
        partner = row["preferredName_B"] if row["preferredName_A"].upper() == seed.upper() else row["preferredName_A"]
        if partner in selected_proteins:
            continue

        fam = fetch_uniprot_family(partner)
        has_human = "9606" in fam
        human_len = len(fam["9606"]["sequence"]) if has_human else 0

        if len(fam) >= 3 and has_human and human_len <= 1000:
            valid_families[partner] = fam
            selected_proteins.append(partner)
            print(f"   [{len(selected_proteins)}/21] {partner} ACCEPTED ({len(fam)} species, human len={human_len})")
        else:
            print(f"   [SKIP] {partner} (species={len(fam)}, human_len={human_len})")

    print(f"4. Fetching intra-network interactions among all {len(selected_proteins)} proteins...")
    network_df = retrieve_network_string(selected_proteins)
    print(f"   Retrieved {len(network_df)} unique interactions among the 21 proteins.")

    retrieval_date = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    dataset = {
        "seed": seed,
        "retrieval_date": retrieval_date,
        "proteins": selected_proteins,
        "families": valid_families,
        "network_edges": network_df.to_dict(orient="records")
    }

    out_path = os.path.join(DATA_DIR, f"{seed}_dataset.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(dataset, f, indent=2)

    print(f"\nSUCCESS! Saved complete offline dataset to {out_path} on {retrieval_date}.")


if __name__ == "__main__":
    fetch_and_save_all("CASP3")
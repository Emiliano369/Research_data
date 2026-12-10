#bibliophiles
import numpy as np
import pandas as pd
from Bio import PDB
from Bio.PDB import PPBuilder

class Pane():
    def __LerFasta(self, file_path):
        # Recebe o Fasta, o quebra e cria um df
        parser = PDB.PDBParser()
        structure = parser.get_structure("prot", file_path)
        # Build polypeptides to handle chain breaks
        ppb = PPBuilder()
        data = {'ResNum': [], 'ResName': []}
        for model in structure:
            for chain in model:
                polypeptides = ppb.build_peptides(chain)
                for poly in polypeptides:
                    for res in poly:
                        data['ResNum'].append(res.id[1])
                        data['ResName'].append(res.resname)

        self.__df1 = pd.DataFrame(data)

    def __CriaEscalas(self):
        dic2 = {
            'ResName': ['PHE', 'MET', 'ILE', 'LEU', 'TRP', 'VAL', 'CYS', 'TYR', 'ALA', 'HIS', 'GLY', 'THR', 'PRO', 'ARG','SER', 'GLN', 'GLU', 'ASN', 'ASP', 'LYS'],
            'residuo': ['F', 'M', 'I', 'L', 'W', 'V', 'C', 'Y', 'A', 'H', 'G', 'T', 'P', 'R', 'S', 'Q', 'E', 'N', 'D', 'K'],
            'carga':   [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, -1, 0, -1, 1],
            'hidro':   [0.944, 0.592, 0.859, 0.944, 1.000, 0.556, 0.197, 0.430, 0.148, 0.148, 0.000, 0.000, 0.148, 0.000, 0.000, 0.000, 0.000, 0.000, 0.000, 0.000]}

        self.__df2 = pd.DataFrame(dic2)

        dic3 = {'W': range(12, 41), 'MaxScore': [16.63, 18.52, 20.61, 22.64, 24.86, 27.05,
                                                 29.37, 31.70, 34.13, 36.59, 39.11, 41.70,
                                                 44.32, 47.03, 49.74, 52.56, 55.36, 58.29,
                                                 61.19, 64.21, 67.22, 70.32, 73.43, 76.62,
                                                 79.82, 83.08, 86.39, 89.72, 93.12]}
        self.__df3 = pd.DataFrame(dic3)

    def __PreencheEscalas(self):
        self.__df1 = self.__df1.merge(self.__df2, on='ResName', how='left')

    def __CalculaAS(self):
        self.__df1['AS'] = 0.0
        self.__df1['PI'] = 0
        self.__df1['PF'] = 0
        m = 0.7
        n = 0.8

        for row in self.__df1.index.tolist():
            for t in self.__df3.index.tolist():
                if row + self.__df3['W'][t] - 1 <= self.__df1.index.max():
                    c = self.__df1[(self.__df1['ResNum'] >= row + 1) & (self.__df1['ResNum'] <= row + self.__df3['W'][t])]['carga'].sum()
                    h = self.__df1[(self.__df1['ResNum'] >= row + 1) & (self.__df1['ResNum'] <= row + self.__df3['W'][t])]['hidro'].sum()
                    if c > 0:
                       AS = (((c**m) * (h**n)) / self.__df3['MaxScore'][t]) * self.__df3['W'][t]
                       if AS > self.__df1.at[row, 'AS']:
                          self.__df1.at[row, 'AS'] = AS
                          self.__df1.at[row, 'PI'] = row + 1
                          self.__df1.at[row, 'PF'] = row + self.__df3['W'][t]
            if self.__df1.at[row, 'PF'] == 0:
                self.__df1.at[row, 'PI'] = row + 1
                if row <= self.__df1.index.max() - 12:
                    self.__df1.at[row, 'PF'] = row + 12
                else:
                    self.__df1.at[row, 'PF'] = self.__df1.index.max() + 1

    def __EstendeAS(self):
        self.__df1.reset_index(drop=True, inplace=True)

        for row in self.__df1.index.tolist():
            ASMax = self.__df1[(self.__df1['PI'] <= self.__df1.at[row, 'ResNum']) & (self.__df1['PF'] >= self.__df1.at[row, 'ResNum'])]['AS'].max()
            index = self.__df1.index[(self.__df1['PI'] <= self.__df1.at[row, 'ResNum']) & (self.__df1['PF'] >= self.__df1.at[row, 'ResNum']) & (self.__df1['AS'] == ASMax)][0]
            self.__df1.at[row, 'PI'] = self.__df1.at[index, 'PI']
            self.__df1.at[row, 'PF'] = self.__df1.at[index, 'PF']
            self.__df1.at[row, 'AS'] = ASMax

    def __ConverteAS(self):
        for row in self.__df1.index.tolist():
            self.__df1.at[row, 'Probability'] = 0.0
            probability = (self.__df1.at[row, 'AS'] - 5.6304) / 1.2067
            if probability >= 10.00:
                probability = 9.99
            if probability > 0:
                self.__df1.at[row, 'Probability'] = probability

    def __init__(self, file_path):
        self.__LerFasta(file_path)
        self.__CriaEscalas()
        self.__PreencheEscalas()
        self.__CalculaAS()
        self.__EstendeAS()
        self.__ConverteAS()

    def probability(self):
        # return the score along the protein sequence
        df2 = self.__df1.filter(items=['ResNum', 'Probability'])

        return df2

    def fragments(self):
        df3 = self.__df1.filter(items=['Probability', 'PI', 'PF'])
        df3.drop_duplicates(inplace=True)
        df3.sort_values(by='Probability', ascending=False, inplace=True)
        df3.reset_index(drop=True, inplace=True)

        return df3

if __name__ == '__main__':
    pane = Pane('AF-A0A0A1I6E7-F1-model_v6.pdb')



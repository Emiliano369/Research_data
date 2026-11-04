# import libraries
import numpy as np
import pandas as pd
import random
from Bio import PDB
from Bio.PDB import PPBuilder
import math

# sets the code classes and their methods
class HAMP:
    # class HAMP that analyses the protein file

    def _set_degrees(self):
        # Load the structure
        parser = PDB.PDBParser()
        structure = parser.get_structure("prot", self.path)
        # Build polypeptides to handle chain breaks
        ppb = PPBuilder()
        data = {'ResNum': [], 'Residue': [], 'PHI': [], 'PSI': []}

        for model in structure:
            for chain in model:
                polypeptides = ppb.build_peptides(chain)
                for poly in polypeptides:
                    # get_phi_psi_list() returns a list of (phi, psi) tuples in radians
                    phi_psi_list = poly.get_phi_psi_list()

                    for res, (phi, psi) in zip(poly, phi_psi_list):
                        # Convert radians to degrees if needed
                        phi_deg = math.degrees(phi) if phi else 0
                        psi_deg = math.degrees(psi) if psi else 0
                        data['ResNum'].append(res.id[1])
                        data['Residue'].append(res.resname)
                        data['PHI'].append(phi_deg)
                        data['PSI'].append(psi_deg)

        self.__df1 = pd.DataFrame(data)
        self.__df1['chi1'] = 0.0
        self.__df1['chi2'] = 0.0
        self.__df1['chi3'] = 0.0
        self.__df1['chi4'] = 0.0

        for model in structure:
            for chain in model:
                chain.atom_to_internal_coordinates(verbose=False)
                for residue in chain.get_residues():
                    if residue.internal_coord:
                        for chi_name in ["chi1", "chi2", "chi3", "chi4"]:
                            if isinstance(residue.internal_coord.get_angle(chi_name), float):
                                self.__df1.at[residue.id[1] - 1, chi_name] = residue.internal_coord.get_angle(chi_name)

    def _set_scales(self):
        # set the scales used in the method
        scale = {
            'Residue': ['PHE', 'MET', 'ILE', 'LEU', 'TRP', 'VAL', 'CYS', 'TYR', 'ALA', 'HIS', 'GLY', 'THR', 'PRO',
                        'ARG','SER', 'GLN', 'GLU', 'ASN', 'ASP', 'LYS'],
            'ResCode': ['F', 'M', 'I', 'L', 'W', 'V', 'C', 'Y', 'A', 'H', 'G', 'T', 'P', 'R', 'S', 'Q', 'E', 'N', 'D', 'K'],
            'ParkerScale': [0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.84, 0.04, 0.05, 0.00, 0.56, 0.07, 0.38, 0.02, 0.50, 0.36, 1.00],
            'YoungScale': [1.00, 0.62, 0.83, 0.88, 0.52, 0.62, 0.29, 0.71, 0.42, 0.00, 0.00, 0.00, 0.82, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00],
            'ChargeScale': [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, -1, 0, -1, 1],
            'LinScale': [5, 4, 3, 3, 11, 3, 1, 10, 2, 19, 1, 11, 7, 20, 6, 14, 18, 6, 9, 44]}
        scales = pd.DataFrame(scale)
        self.__df1 = self.__df1.merge(scales, on='Residue', how='left')

    def _calc_delta_degrees(self, sigPSI, PSI, PHI, CHI1):

        if math.copysign(1, PSI) == math.copysign(1, PHI):
            sigCHI1 = -sigPSI
        else:
            sigCHI1 = sigPSI

        DeltaCHI1 = sigCHI1 * math.cos(CHI1)

        DeltaCHI2 = sigCHI1 * math.sin(CHI1)

        return DeltaCHI1, DeltaCHI2


    def _set_delta_degrees(self):
        self.__df1['DeltaPHI'] = 0.0
        self.__df1['DeltaPSI'] = 0.0
        sigPSI = 1.0
        sigPHI = 1.0
        for row in self.__df1.index.tolist():
            CHI1 = math.radians(self.__df1.at[row, 'chi1'])

            if row == 0:
                # the first residue's delta vectors are set as 0(0.0, 0.0)

                PSI = -1.0

                PHI = 1.0

                self.__df1.at[row, 'DeltaPHI'], self.__df1.at[row, 'DeltaPSI'] = self._calc_delta_degrees(sigPSI, PSI, PHI, CHI1)

                continue

            elif row == 1:
                if math.copysign(1, self.__df1.at[row - 1, 'PSI']) == math.copysign(1, self.__df1.at[row - 1, 'PHI']):
                    sigPHI = -sigPHI

                PSI = math.copysign(1, self.__df1.at[row - 1, 'PSI'])

                PHI = math.copysign(1, self.__df1.at[row, 'PHI'])

                self.__df1.at[row, 'DeltaPHI'], self.__df1.at[row, 'DeltaPSI'] = self._calc_delta_degrees(sigPSI, PSI, PHI, CHI1)

                continue

            else:
                # calcs sigPHI and sig PSI
                if math.copysign(1, self.__df1.at[row - 1, 'PSI']) == math.copysign(1, self.__df1.at[row - 1, 'PHI']):
                    sigPHI = -sigPHI
                if math.copysign(1, self.__df1.at[row - 2, 'PSI']) == math.copysign(1, self.__df1.at[row - 1, 'PHI']):
                    sigPSI = -sigPSI

                PSI = math.copysign(1, self.__df1.at[row-1, 'PSI'])

                PHI = math.copysign(1, self.__df1.at[row, 'PHI'])

                self.__df1.at[row, 'DeltaPHI'], self.__df1.at[row, 'DeltaPSI'] = self._calc_delta_degrees(sigPSI, PSI, PHI, CHI1)

    def _set_vectors(self):
        # calc the vector's components for Young, Park and Charge scales
        self.__df1['YPHI'] = 0.0
        self.__df1['YPSI'] = 0.0
        self.__df1['PPHI'] = 0.0
        self.__df1['PPSI'] = 0.0
        for row in self.__df1.index.tolist():
            # calcs Young vector's components
            # YPHI
            self.__df1.at[row, 'YPHI'] = self.__df1.at[row, 'YoungScale'] * self.__df1.at[row, 'DeltaPHI']
            # YPSI
            self.__df1.at[row, 'YPSI'] = self.__df1.at[row, 'YoungScale'] * self.__df1.at[row, 'DeltaPSI']

            # PPHI
            self.__df1.at[row, 'PPHI'] = self.__df1.at[row, 'ParkerScale'] * self.__df1.at[row, 'DeltaPHI']
            # PPSI
            self.__df1.at[row, 'PPSI'] = self.__df1.at[row, 'ParkerScale'] * self.__df1.at[row, 'DeltaPSI']

    def _set_quadrant_points(self):
        # calc the quadrant points for every residue in the peptide chain based on their delta degrees
        self.__df1['QP'] = 0
        for row in self.__df1.index.tolist():
            if self.__df1.at[row, 'DeltaPHI'] >= 0 and self.__df1.at[row, 'DeltaPSI'] >= 0:
                self.__df1.at[row, 'QP'] = 1
            elif self.__df1.at[row, 'DeltaPHI'] < 0 and self.__df1.at[row, 'DeltaPSI'] >= 0:
                self.__df1.at[row, 'QP'] = 2
            elif self.__df1.at[row, 'DeltaPHI'] < 0 and self.__df1.at[row, 'DeltaPSI'] < 0:
                self.__df1.at[row, 'QP'] = 3
            else:
                self.__df1.at[row, 'QP'] = 4

    def _set_random_fragments(self):
        # set the random fragments for the sequence
        data = {'PI': [], 'PF': [], 'PM': []}

        if self.__df1['ResNum'].max() >= 42:
            cicles = int((43 / 2) * ((self.__df1['ResNum'].max() - 42) + (self.__df1['ResNum'].max() - 7)))
        else:
            cicles = int((43 / 2) * 35)

        cicles = math.ceil(cicles / (1 + (cicles * (0.05 ** 2))))

        for i in range(cicles):
            data['PI'].append(random.randint(1, self.__df1['ResNum'].max() - 7))
            if self.__df1['ResNum'].max() - data['PI'][i] >= 42:
                data['PF'].append(data['PI'][i] + random.randint(7, 42))
            else:
                data['PF'].append(data['PI'][i] + random.randint(7, self.__df1['ResNum'].max() - data['PI'][i]))
            data['PM'].append(int((data['PI'][i] + data['PF'][i]) / 2))
        self.__df2 = pd.DataFrame(data)

    def _set_fragment_vectors(self):
        # calcs the resultant vectors for each random fragment generated
        self.__df2['VY'] = 0
        self.__df2['VP'] = 0
        self.__df2['K'] = ''
        for row in self.__df2.index.tolist():
            # calcs the Young vector
            sYPHI = self.__df1.loc[(self.__df1['ResNum'] >= self.__df2.at[row, 'PI']) & (
                    self.__df1['ResNum'] <= self.__df2.at[row, 'PF'])]['YPHI'].sum()
            sYPSI = self.__df1.loc[(self.__df1['ResNum'] >= self.__df2.at[row, 'PI']) & (
                    self.__df1['ResNum'] <= self.__df2.at[row, 'PF'])]['YPSI'].sum()
            if sYPHI >= 0 and sYPSI >= 0:
                self.__df2.at[row, 'VY'] = 1
            elif sYPHI < 0 and sYPSI >= 0:
                self.__df2.at[row, 'VY'] = 2
            elif sYPHI < 0 and sYPSI < 0:
                self.__df2.at[row, 'VY'] = 3
            else:
                self.__df2.at[row, 'VY'] = 4

            # calcs the Park vector
            sPPHI = self.__df1.loc[(self.__df1['ResNum'] >= self.__df2.at[row, 'PI']) & (
                    self.__df1['ResNum'] <= self.__df2.at[row, 'PF'])]['PPHI'].sum()
            sPPSI = self.__df1.loc[(self.__df1['ResNum'] >= self.__df2.at[row, 'PI']) & (
                    self.__df1['ResNum'] <= self.__df2.at[row, 'PF'])]['PPSI'].sum()
            if sPPHI >= 0 and sPPSI >= 0:
                self.__df2.at[row, 'VP'] = 1
            elif sPPHI < 0 and sPPSI >= 0:
                self.__df2.at[row, 'VP'] = 2
            elif sPPHI < 0 and sPPSI < 0:
                self.__df2.at[row, 'VP'] = 3
            else:
                self.__df2.at[row, 'VP'] = 4

            # sets the key label
                self.__df2.at[row, 'K'] = f"{self.__df2.at[row, 'VP']}{self.__df2.at[row, 'VY']}"

    def _set_hit(self):
        # defines if the fragment meet the hit conditions
        self.__df2['Hit'] = 0

        for row in self.__df2.index.tolist():

            # check conditions for the charged face
            c1 = sum(self.__df1.loc[(self.__df1['ResNum'] >= self.__df2.at[row, 'PI']) & (
                        self.__df1['ResNum'] <= self.__df2.at[row, 'PF'])]['QP'] == self.__df2.at[row, 'VP']) < int(
                (self.__df2.at[row, 'PF'] - self.__df2.at[row, 'PI'] + 1) / 4)

            # check conditions for the apolar face
            c2 = sum(self.__df1.loc[(self.__df1['ResNum'] >= self.__df2.at[row, 'PI']) & (
                    self.__df1['ResNum'] <= self.__df2.at[row, 'PF'])]['QP'] == self.__df2.at[row, 'VY']) < int(
                (self.__df2.at[row, 'PF'] - self.__df2.at[row, 'PI'] + 1) / 4)

            # check the net charge of the fragment
            c3 = self.__df1[(self.__df1['ResNum'] >= self.__df2.at[row, 'PI']) & (
                    self.__df1['ResNum'] <= self.__df2.at[row, 'PF'])]['ChargeScale'].sum() <= 1

            # check if the faces dont coincide
            c4 = self.__df2.at[row, 'VY'] == self.__df2.at[row, 'VP']

            if (c1 or c2 or c3 or c4):
                self.__df2.at[row, 'Hit'] = 0
            else:
                self.__df2.at[row, 'Hit'] = 1

    def _calc_prob(self):
        # calcs the probability of hit for each fragment
        self.__df2['P'] = 0.0000
        for row in self.__df2.index.tolist():
            if self.__df2.at[row, 'Hit'] == 1:
                n = len(self.__df2[(self.__df2['PM'] >= self.__df2.at[row, 'PI']) & (self.__df2['PM'] <= self.__df2.at[row, 'PF']) & (self.__df2['K'] == self.__df2.at[row, 'K'])]['Hit'])
                k = self.__df2[(self.__df2['PM'] >= self.__df2.at[row, 'PI']) & (self.__df2['PM'] <= self.__df2.at[row, 'PF']) & (self.__df2['K'] == self.__df2.at[row, 'K'])]['Hit'].sum()
                p = self.__df2[(self.__df2['PM'] >= self.__df2.at[row, 'PI']) & (self.__df2['PM'] <= self.__df2.at[row, 'PF'])]['Hit'].mean()
                c = math.comb(n, k)
                b = c * (p ** k) * ((1 - p) ** (n - k))
                if k <= round(n*p, 0):
                    self.__df2.at[row, 'P'] = b
                else:
                    self.__df2.at[row, 'P'] = 0.9999 - b

    def _set_results(self):
        # sets the results dataframe with the selected fragments
        self.__df3 = self.__df1[['ResNum']]
        self.__df3['Probability'] = 0.0
        self.__df3['Start'] = 0
        self.__df3['End'] = 0
        self.__df3['Sequence'] = ''
        self.__df3['Charged surface'] = ''
        self.__df3['Charge (e)'] = 0.0
        self.__df3['Apolar surface'] = ''
        self.__df3['Area (nm²)'] = 0
        self.__df3['VP'] = 0
        self.__df3['VY'] = 0
        for row in self.__df3.index.tolist():
            if self.__df2[(self.__df2['PI'] <= self.__df3.at[row, 'ResNum']) & (self.__df2['PF'] >= self.__df3.at[row, 'ResNum'])].empty:
                continue

            self.__df3.at[row, 'Probability'] = self.__df2[(self.__df2['PI'] <= self.__df3.at[row, 'ResNum']) & (self.__df2['PF'] >= self.__df3.at[row, 'ResNum'])]['P'].max()

            index = self.__df2.index[(self.__df2['PI'] <= self.__df3.at[row, 'ResNum']) & (self.__df2['PF'] >= self.__df3.at[row, 'ResNum']) & (self.__df2['P'] == self.__df3.at[row, 'Probability'])][0]

            self.__df3.at[row, 'Start'] = self.__df2.at[index, 'PI']

            self.__df3.at[row, 'End'] = self.__df2.at[index, 'PF']

            self.__df3.at[row, 'Sequence'] = self.__df1[(self.__df1['ResNum'] >= self.__df3.at[row, 'Start']) & (
                        self.__df1['ResNum'] <= self.__df3.at[row, 'End'])][
                'ResCode'].str.cat()

            self.__df3.at[row, 'VP'] = self.__df2.at[index, 'VP']

            self.__df3.at[row, 'VY'] = self.__df2.at[index, 'VY']

            df = self.__df1.filter(items=['ResNum', 'ResCode', 'ChargeScale', 'LinScale', 'QP'])
            df = df[(df['ResNum'] >= self.__df3.at[row, 'Start']) & (df['ResNum'] <= self.__df3.at[row, 'End'])]
            df.reset_index(drop=True, inplace=True)

            for i in df.index.tolist():
                if df.at[i, 'QP'] == self.__df3.at[row, 'VP']:
                    self.__df3.at[row, 'Charged surface'] += df.at[i, 'ResCode']
                    self.__df3.at[row, 'Charge (e)'] += df.at[i, 'ChargeScale']
                    self.__df3.at[row, 'Apolar surface'] += '_'
                elif df.at[i, 'QP'] == self.__df3.at[row, 'VY']:
                    self.__df3.at[row, 'Apolar surface'] += df.at[i, 'ResCode']
                    self.__df3.at[row, 'Area (nm²)'] += df.at[i, 'LinScale']
                    self.__df3.at[row, 'Charged surface'] += '_'
                else:
                    self.__df3.at[row, 'Charged surface'] += '_'
                    self.__df3.at[row, 'Apolar surface'] += '_'

        self.__df3.drop(['VP', 'VY'], axis=1, inplace=True)

    def __init__(self, file_path):
        # initializes the class by receiving the file path and calling the construction methods
        self.path = file_path

        # create and fill the first dataframe with peptide chain's information
        self._set_degrees()
        self._set_scales()
        self._set_delta_degrees()
        self._set_vectors()
        self._set_quadrant_points()

        # create and fill the second dataframe with random fragments and "hit" information
        self._set_random_fragments()
        self._set_fragment_vectors()
        self._set_hit()
        self._calc_prob()

        # summarize the second dataset by the residue number
        self._set_results()

    def probability(self):
        # return the score along the protein sequence
        df4 = self.__df3.filter(items=['ResNum', 'Probability'])

        return df4

    def fragments(self, cut):
        # returns the selected fragments based on the cut
        df5 = self.__df3.drop('ResNum', axis=1, inplace=False)
        df5 = df5[df5['Probability'] >= cut]
        df5.drop_duplicates(inplace=True)
        df5.sort_values(by='Probability', ascending=False, inplace=True)
        df5.reset_index(drop=True, inplace=True)

        return df5
        
if __name__ == '__main__':
    HM = HAMP('AF-P0DRH6-F1-model_v6.pdb')
    print(HM.fragments(0.5))

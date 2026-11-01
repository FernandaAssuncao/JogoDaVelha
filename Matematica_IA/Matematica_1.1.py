from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report
import customtkinter as ctk
import os
import joblib


class Matematica:
    nome_arquivo = 'modelo_primo.joblib'

    @staticmethod
    def __gerar_pistas(n):
        return [n % 2, n % 3, n % 5, n % 7, n % 11, n % 13, n % 17, n % 19, n % 23, n % 29, n % 31,
                n % 37, n % 41, n % 43, n % 47]

    def __init__(self):
        self.modelo = RandomForestClassifier(n_estimators=100, max_depth=14, random_state=42)
        self.primo_ou_nao = False
        self.__salvar_modelo()

    def __treinar_ia(self):
        x = []
        y = []
        for c in range(1, 10001):
            pistas = self.__gerar_pistas(c)
            x.append(pistas)
            d = [i for i in range(c, 0, -1) if c % i == 0]
            y.append(1 if len(d) == 2 else 0)
        x_treino, x_test, y_treino, y_test = train_test_split(x, y,
                                                              test_size=0.2,
                                                              random_state=42,
                                                              stratify=y)
        self.modelo.fit(x_treino, y_treino)
        previsoes = self.modelo.predict(x_test)
        print(f'Accuracy: {accuracy_score(y_test, previsoes):.4f}')
        print(f'Precision: {precision_score(y_test, previsoes):.4f}')
        print(f'Recall: {recall_score(y_test, previsoes):.4f}')
        print(f'F1 score {f1_score(y_test, previsoes):.4f}')
        print(f'Classification report {classification_report(y_test, previsoes)}')

    def prever(self, numero):
        pistas = [self.__gerar_pistas(numero)]
        resultado = self.modelo.predict(pistas)
        if resultado[0] == 1:
            self.primo_ou_nao = True
        else:
            self.primo_ou_nao = False

    def __salvar_modelo(self):
        joblib.dump(self.modelo, self.nome_arquivo)

    def verificar(self):
        if os.path.exists(self.nome_arquivo):
            self.modelo = joblib.load(self.nome_arquivo)
        else:
            self.__treinar_ia()
            self.__salvar_modelo()


class InterfaceMatematica(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.ia = Matematica()
        self.arquivo_historico = 'Historico.text'

        self.title('Matematica')
        self.geometry('450x450')
        self._set_appearance_mode('dark')
        self.columnconfigure(0, weight=1)

        self.frame = ctk.CTkFrame(self, border_color='#C71585', border_width=1)
        self.frame.grid(row=1, column=0, columnspan=4, pady=20, padx=20, sticky='nsew')

        self.titulo_frame = ctk.CTkLabel(self.frame, text='Historico de\n Números:', text_color='#C71585',
                                         font=('Century Gothic', 15, 'bold'), height=40, corner_radius=10)
        self.titulo_frame.grid(row=0, column=0, columnspan=2, pady=20, padx=20)

        self.conteudo_frame = ctk.CTkTextbox(
            self.frame,
            height=120,  # Altura fixa com rolagem interna
            text_color="#DB7093",
            font=("Arial", 12, "bold"),
            border_color="#FF69B4",
            border_width=1,
            corner_radius=10,
        )
        self.conteudo_frame.grid(row=0, column=2, columnspan=2, pady=20, padx=20)
        self.frame.columnconfigure(0, weight=1)

        self.atualizar_historico()

        self.titulo = ctk.CTkLabel(self, text='Matematica com IA', text_color='#FF1493', fg_color='#1A1A1A',
                                   font=('Century Gothic', 25, 'bold'), height=60, corner_radius=20)
        self.titulo.grid(row=0, column=0, columnspan=4, pady=20, padx=20, sticky='nsew')

        self.mensagem = ctk.CTkLabel(self, text='Digite um número para saber\n se é primo ou composto!',
                                     text_color='#DB7093', font=('Arial', 12, 'bold'))
        self.mensagem.grid(row=2, column=0, columnspan=2, pady=20, padx=20, sticky='nsew')

        self.campo = ctk.CTkEntry(self, border_color='#FF1493', border_width=2, corner_radius=50)
        self.campo.grid(row=2, column=2, columnspan=2, pady=20, padx=20, sticky='nsew')
        self.campo.bind("<Return>", lambda event: self.gerar_resposta())

        self.resposta = ctk.CTkLabel(self, text='', text_color='#FF1493', font=('Arial', 12, 'bold'))
        self.resposta.grid(row=3, column=0, columnspan=2, pady=20, padx=20, sticky='nsew')

        self.botao = ctk.CTkButton(self, text='Analisar', command=self.gerar_resposta, fg_color='#FF1493',
                                   corner_radius=15, font=('Century Gothic', 14, 'bold'),
                                   border_color='#FF69B4', border_width=1, hover_color='#C71585')
        self.botao.grid(row=3, column=2, columnspan=1, pady=20, padx=20, sticky='nsew')

    def gerar_resposta(self):
        try:
            numero = int(self.campo.get())
            self.ia.prever(numero)
            if self.ia.primo_ou_nao:
                texto = f'A IA acha que o numero {numero}\n É PRIMO!!'
                text_res = 'PRIMO'
                cor = '#00FF00'
            else:
                texto = f'A IA acha que o número {numero}\n É COMPOSTO!'
                text_res = 'COMPOSTO'
                cor = '#FF4444'
            self.resposta.configure(text=texto, text_color=cor)
            self.campo.configure(border_color=cor)
            self.adicionar_no_arquivo(numero, text_res)
            self.atualizar_historico()
            self.campo.delete(0, 'end')
        except ValueError:
            self.resposta.configure(text='ERRO, DIGITE UM VALOR INTEIRO', text_color='#FF0000')
            self.campo.configure(border_color='#FF0000')

    def atualizar_historico(self):
        if not os.path.exists(self.arquivo_historico):
            with open(self.arquivo_historico, 'w') as f:
                pass
        with open(self.arquivo_historico, 'r', encoding='UTF-8') as arquivo:
            conteudo = arquivo.read()
        self.conteudo_frame.configure(
            state="normal"
        )  # Permite alterar o texto
        self.conteudo_frame.delete("0.0", "end")  # Limpa o conteúdo anterior
        self.conteudo_frame.insert("0.0", conteudo)  # Insere o novo histórico
        self.conteudo_frame.see("end")  # Rola automaticamente para o final
        self.conteudo_frame.configure(
            state="disabled"
        )

    def adicionar_no_arquivo(self, numero, resposta_texto):
        with open(self.arquivo_historico, 'a', encoding='UTF-8') as arquivo:
            arquivo.write(f'{numero}: {resposta_texto}\n')

if __name__ == '__main__':
    interface = InterfaceMatematica()
    interface.mainloop()

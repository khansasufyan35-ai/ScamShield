
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path


class DataAnalyzer:

    def __init__(self):
        self.base_path = Path(__file__).parent

        self.data_path = (
            self.base_path
            / "data"
            / "sms_dataset.csv"
            / "SMSSpamCollection"
        )

        self.charts_path = self.base_path / "charts"
        self.charts_path.mkdir(exist_ok=True)

        self.df = None

    # Load dataset
    def load(self):
        self.df = pd.read_csv(
            self.data_path,
            sep="\t",
            header=None,
            names=["label", "message"],
            encoding="latin-1"
        )

        print("Dataset loaded successfully!")
        print("Dataset shape:", self.df.shape)

        print("\nFirst 5 rows:")
        print(self.df.head())

        print("\nDataset information:")
        print(self.df.info())

        print("\nDataset description:")
        print(self.df.describe(include="all"))

    # Clean dataset
    def clean(self):
        print("\nMissing values:")
        print(self.df.isnull().sum())

        print("\nDuplicate rows:")
        print(self.df.duplicated().sum())

        rows_before = len(self.df)

        self.df = self.df.dropna()
        self.df = self.df.drop_duplicates()

        self.df["message"] = (
            self.df["message"]
            .astype(str)
            .str.strip()
        )

        self.df["label"] = (
            self.df["label"]
            .astype(str)
            .str.strip()
            .str.lower()
        )

        self.df = self.df[
            self.df["label"].isin(["ham", "spam"])
        ]

        self.df["message_length"] = (
            self.df["message"].str.len()
        )

        rows_after = len(self.df)

        print("\nRows before cleaning:", rows_before)
        print("Rows after cleaning:", rows_after)
        print("Rows removed:", rows_before - rows_after)

        clean_path = self.base_path / "data" / "clean.csv"

        self.df.to_csv(clean_path, index=False)

        print("\nCleaned dataset saved:", clean_path)

    # Q1: Count spam and normal messages
    def answer_q1(self):
        counts = self.df["label"].value_counts()

        print("\nQ1: Number of spam and normal messages")
        print(counts)

        counts.rename(
            index={"ham": "Normal", "spam": "Spam"}
        ).plot(kind="bar")

        plt.title("Spam vs Normal Messages")
        plt.xlabel("Message Type")
        plt.ylabel("Number of Messages")
        plt.tight_layout()

        plt.savefig(self.charts_path / "q1_chart.png")
        plt.close()

    # Q2: Calculate spam percentage
    def answer_q2(self):
        percentages = (
            self.df["label"].value_counts(normalize=True) * 100
        )

        print("\nQ2: Percentage of spam and normal messages")
        print(percentages.round(2))

        percentages.rename(
            index={"ham": "Normal", "spam": "Spam"}
        ).plot(kind="pie", autopct="%1.1f%%")

        plt.title("Spam and Normal Message Percentage")
        plt.ylabel("")
        plt.tight_layout()

        plt.savefig(self.charts_path / "q2_chart.png")
        plt.close()

    # Q3: Compare average message length
    def answer_q3(self):
        averages = self.df.groupby(
            "label"
        )["message_length"].mean()

        print("\nQ3: Average message length")
        print(averages.round(2))

        for label in ["ham", "spam"]:
            messages = self.df.loc[
                self.df["label"] == label,
                "message_length"
            ]

            plt.hist(
                messages,
                bins=30,
                alpha=0.6,
                label=label
            )

        plt.title("Message Length Distribution")
        plt.xlabel("Message Length (characters)")
        plt.ylabel("Number of Messages")
        plt.legend()
        plt.tight_layout()

        plt.savefig(self.charts_path / "q3_chart.png")
        plt.close()

    # Q4: Find common spam words
    def answer_q4(self):
        spam_messages = self.df.loc[
            self.df["label"] == "spam",
            "message"
        ]

        words = (
            spam_messages
            .str.lower()
            .str.findall(r"\b[a-z]{3,}\b")
            .explode()
        )

        common_words = words.value_counts().head(10)

        print("\nQ4: Common words in spam messages")
        print(common_words)

        common_words.sort_values().plot(kind="barh")

        plt.title("10 Common Words in Spam Messages")
        plt.xlabel("Frequency")
        plt.ylabel("Word")
        plt.tight_layout()

        plt.savefig(self.charts_path / "q4_chart.png")
        plt.close()

    # Q5: Analyze spam rate by message length
    def answer_q5(self):
        bins = [0, 50, 100, 150, 200, 500, 1000]

        self.df["length_group"] = pd.cut(
            self.df["message_length"],
            bins=bins
        )

        self.df["is_spam"] = (
            self.df["label"] == "spam"
        )

        spam_rate = (
            self.df.groupby(
                "length_group",
                observed=False
            )["is_spam"].mean() * 100
        )

        print("\nQ5: Spam percentage by message length")
        print(spam_rate.round(2))

        spam_rate.plot(kind="line", marker="o")

        plt.title("Spam Rate by Message Length")
        plt.xlabel("Message Length Group")
        plt.ylabel("Spam Percentage")
        plt.xticks(rotation=30)
        plt.tight_layout()

        plt.savefig(self.charts_path / "q5_chart.png")
        plt.close()

    # Run complete analysis
    def run(self):
        self.load()
        self.clean()

        self.answer_q1()
        self.answer_q2()
        self.answer_q3()
        self.answer_q4()
        self.answer_q5()

        print("\nAnalysis completed successfully!")
        print("Check the data and charts folders.")


if __name__ == "__main__":
    analyzer = DataAnalyzer()
    analyzer.run()


import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path


class WebsiteAnalyzer:

    def __init__(self):
        self.base_path = Path(__file__).parent

        self.data_path = (
            self.base_path
            / "data"
            / "processed"
            / "cleaned_phishing_dataset.csv"
        )

        self.charts_path = self.base_path / "charts"
        self.charts_path.mkdir(exist_ok=True)

        self.df = None

    # Load website dataset
    def load(self):
        self.df = pd.read_csv(self.data_path)

        print("\nWebsite dataset loaded!")
        print("Original shape:", self.df.shape)

        print("\nColumns:")
        print(self.df.columns.tolist())

    # Clean dataset
    def clean(self):
        print("\nMissing values:")
        print(self.df.isnull().sum().sum())

        print("\nDuplicate rows:")
        print(self.df.duplicated().sum())

        rows_before = len(self.df)

        # Convert string columns to numeric values
        for column in self.df.columns:
            self.df[column] = pd.to_numeric(
                self.df[column],
                errors="coerce"
            )

        self.df = self.df.dropna()
        self.df = self.df.drop_duplicates()

        # Dataset labels: 1 = legitimate, -1 = phishing
        self.df["Website_Type"] = self.df["Result"].map({
            1: "Legitimate",
            -1: "Phishing"
        })

        rows_after = len(self.df)

        print("\nRows before cleaning:", rows_before)
        print("Rows after cleaning:", rows_after)
        print("Rows removed:", rows_before - rows_after)

        clean_path = (
            self.base_path
            / "data"
            / "processed"
            / "clean_phishing.csv"
        )

        self.df.to_csv(clean_path, index=False)

        print("\nClean website data saved:", clean_path)

    # Q1: Count phishing and legitimate websites
    def answer_q1(self):
        counts = self.df["Website_Type"].value_counts()

        print("\nQ1: Website class distribution")
        print(counts)

        counts.plot(kind="bar")

        plt.title("Phishing vs Legitimate Websites")
        plt.xlabel("Website Type")
        plt.ylabel("Number of Records")
        plt.tight_layout()

        plt.savefig(
            self.charts_path / "website_q1_chart.png"
        )
        plt.close()

    # Q2: Website class percentages
    def answer_q2(self):
        percentages = (
            self.df["Website_Type"]
            .value_counts(normalize=True) * 100
        )

        print("\nQ2: Website class percentages")
        print(percentages.round(2))

        percentages.plot(
            kind="pie",
            autopct="%1.1f%%"
        )

        plt.title("Website Class Percentages")
        plt.ylabel("")
        plt.tight_layout()

        plt.savefig(
            self.charts_path / "website_q2_chart.png"
        )
        plt.close()

    # Q3: URL length feature by website type
    def answer_q3(self):
        averages = self.df.groupby(
            "Website_Type"
        )["URL_Length"].mean()

        print("\nQ3: Average URL_Length feature value")
        print(averages.round(2))

        averages.plot(kind="bar")

        plt.title("URL Length Feature by Website Type")
        plt.xlabel("Website Type")
        plt.ylabel("Average Encoded Feature Value")
        plt.tight_layout()

        plt.savefig(
            self.charts_path / "website_q3_chart.png"
        )
        plt.close()

    # Q4: SSL state feature by website type
    def answer_q4(self):
        ssl_table = pd.crosstab(
            self.df["Website_Type"],
            self.df["SSLfinal_State"]
        )

        print("\nQ4: SSL final state by website type")
        print(ssl_table)

        ssl_table.plot(kind="bar")

        plt.title("SSL Feature by Website Type")
        plt.xlabel("Website Type")
        plt.ylabel("Number of Records")
        plt.tight_layout()

        plt.savefig(
            self.charts_path / "website_q4_chart.png"
        )
        plt.close()

    # Q5: IP address feature by website type
    def answer_q5(self):
        ip_table = pd.crosstab(
            self.df["Website_Type"],
            self.df["having_IP_Address"]
        )

        print("\nQ5: IP address feature by website type")
        print(ip_table)

        ip_table.plot(kind="bar")

        plt.title("IP Address Feature by Website Type")
        plt.xlabel("Website Type")
        plt.ylabel("Number of Records")
        plt.tight_layout()

        plt.savefig(
            self.charts_path / "website_q5_chart.png"
        )
        plt.close()

    # Run complete website analysis
    def run(self):
        self.load()
        self.clean()

        self.answer_q1()
        self.answer_q2()
        self.answer_q3()
        self.answer_q4()
        self.answer_q5()

        print("\nWebsite analysis completed!")
        print("Check the charts folder.")


if __name__ == "__main__":
    analyzer = WebsiteAnalyzer()
    analyzer.run()

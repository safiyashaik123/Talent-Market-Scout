"""A curated, deterministic skill vocabulary. No LLM, no network.

This list was written by hand; it is NOT mined from any posting data. A skill that is not here can never be
reported, which is why the skills analysis also publishes `catalogue_coverage_pct`.

Alias spec strings:
    "sql"                plain alias, matched case-insensitively
    "=SAS"               "=" prefix: matched case-SENSITIVELY (for acronyms and words that are also common English)
    "Excel!in,at~to,will" "!" suffix: not matched when the NEXT word is one of these ("excel at communication");
                         "~" suffix: not matched when the PREVIOUS word is one of these ("ability to excel").
                         Both guards apply to the verb sense of ordinary English words; case is still ignored.

Words that are ordinary English or too short are never matched bare. For these only phrase aliases exist:
Go, R, Spark, Swift, Rust ("golang", "r programming", "apache spark", ...). Implied skills are never added:
"Django" does not add "Python".
"""
from dataclasses import dataclass

CATALOGUE_VERSION = "2026.12-v2"  # v2: Excel is matched in any case, guarded against the verb


@dataclass(frozen=True)
class Alias:
    text: str
    case_sensitive: bool = False
    not_before: tuple[str, ...] = ()
    not_after: tuple[str, ...] = ()  # words that, when they come right BEFORE the alias, mark an ordinary-English use


@dataclass(frozen=True)
class SkillDef:
    id: str
    name: str
    kind: str  # "technical" | "soft"
    aliases: tuple[Alias, ...]


def parse_alias(spec: str) -> Alias:
    case_sensitive = spec.startswith("=")
    if case_sensitive:
        spec = spec[1:]
    not_before: tuple[str, ...] = ()
    not_after: tuple[str, ...] = ()

    def words(raw: str) -> tuple[str, ...]:
        return tuple(w.strip().lower() for w in raw.split(",") if w.strip())

    if "~" in spec:
        spec, after = spec.split("~", 1)
        not_after = words(after)
    if "!" in spec:
        spec, before = spec.split("!", 1)
        not_before = words(before)
    return Alias(text=spec, case_sensitive=case_sensitive, not_before=not_before, not_after=not_after)


def _skill(kind: str, skill_id: str, name: str, *specs: str) -> SkillDef:
    return SkillDef(skill_id, name, kind, tuple(parse_alias(s) for s in specs))


def _t(skill_id: str, name: str, *specs: str) -> SkillDef:
    return _skill("technical", skill_id, name, *specs)


def _s(skill_id: str, name: str, *specs: str) -> SkillDef:
    return _skill("soft", skill_id, name, *specs)


# Acronyms / words matched case-sensitively or with a following-word guard (disclosed in the README).
CASE_SENSITIVE_OR_GUARDED = (
    "Excel", "SAS", "SAP", "CAD", "PLC", "PMP", "VBA", "REST", "ML", "SPSS", "DAX", "Snowflake", "Flask",
    "iOS", "IaC", "React",
)

CATALOGUE: tuple[SkillDef, ...] = (
    # --- programming languages
    _t("python", "Python", "python", "python3"),
    _t("sql", "SQL", "sql", "t-sql", "pl/sql"),
    _t("r", "R", "r programming", "r language", "rstudio", "r studio"),
    _t("java", "Java", "java"),
    _t("javascript", "JavaScript", "javascript", "java script"),
    _t("typescript", "TypeScript", "typescript"),
    _t("cpp", "C++", "c++"),
    _t("csharp", "C#", "c#", "c sharp"),
    _t("go", "Go", "golang", "go language"),
    _t("rust", "Rust", "rust programming", "rust language", "rustlang"),
    _t("scala", "Scala", "scala"),
    _t("kotlin", "Kotlin", "kotlin"),
    _t("swift", "Swift", "swift programming", "swift language"),
    _t("php", "PHP", "php"),
    _t("ruby", "Ruby", "ruby"),
    _t("matlab", "MATLAB", "matlab"),
    _t("bash", "Bash/shell scripting", "bash", "shell scripting", "shell script", "shell scripts"),
    _t("powershell", "PowerShell", "powershell"),
    _t("sas", "SAS", "=SAS"),
    _t("vba", "VBA", "=VBA", "excel vba"),
    # --- analytics and BI tools
    # Excel is matched in ANY case. The verb ("excel at communication", "ability to excel", "you will excel")
    # is excluded by context: the word after it (in, at, as, under, ...) or the word before it (to, will, you, ...).
    _t("excel", "Excel",
       "Excel!in,at,as,under,within,through,by,when,while,across,among~to,will,would,can,could,should,may,might,must,you,we,they,who,ll",
       "microsoft excel", "ms excel", "ms-excel"),
    _t("power_bi", "Power BI", "power bi", "powerbi", "power-bi"),
    _t("tableau", "Tableau", "tableau"),
    _t("looker", "Looker", "looker", "looker studio"),
    _t("qlik", "Qlik", "qlik", "qlikview", "qlik sense"),
    _t("google_analytics", "Google Analytics", "google analytics", "ga4"),
    _t("google_sheets", "Google Sheets", "google sheets", "gsheets"),
    _t("power_query", "Power Query", "power query"),
    _t("dax", "DAX", "=DAX"),
    _t("spss", "SPSS", "=SPSS"),
    _t("jupyter", "Jupyter", "jupyter"),
    # --- data science and ML
    _t("pandas", "pandas", "pandas"),
    _t("numpy", "NumPy", "numpy"),
    _t("scikit_learn", "scikit-learn", "scikit-learn", "scikit learn", "sklearn"),
    _t("matplotlib", "Matplotlib", "matplotlib"),
    _t("plotly", "Plotly", "plotly"),
    _t("tensorflow", "TensorFlow", "tensorflow"),
    _t("pytorch", "PyTorch", "pytorch"),
    _t("huggingface", "Hugging Face", "hugging face", "huggingface"),
    _t("langchain", "LangChain", "langchain"),
    _t("machine_learning", "Machine learning", "machine learning", "=ML"),
    _t("deep_learning", "Deep learning", "deep learning"),
    _t("nlp", "NLP", "nlp", "natural language processing"),
    _t("computer_vision", "Computer vision", "computer vision"),
    _t("llm", "LLMs", "llm", "llms", "large language model", "large language models"),
    _t("generative_ai", "Generative AI", "generative ai", "gen ai", "genai"),
    _t("statistics", "Statistical analysis", "statistical analysis", "statistical modeling",
       "statistical modelling", "statistics"),
    _t("ab_testing", "A/B testing", "a/b testing", "a/b test", "a/b tests", "ab testing"),
    _t("data_visualization", "Data visualization", "data visualization", "data visualisation", "data viz"),
    _t("data_modeling", "Data modeling", "data modeling", "data modelling"),
    _t("data_mining", "Data mining", "data mining"),
    # --- data engineering and databases
    _t("etl", "ETL/ELT", "etl", "elt"),
    _t("data_warehousing", "Data warehousing", "data warehouse", "data warehouses", "data warehousing"),
    _t("postgresql", "PostgreSQL", "postgresql", "postgres"),
    _t("mysql", "MySQL", "mysql"),
    _t("sql_server", "SQL Server", "sql server", "microsoft sql server", "ms sql", "mssql"),
    _t("mongodb", "MongoDB", "mongodb", "mongo db"),
    _t("redis", "Redis", "redis"),
    _t("elasticsearch", "Elasticsearch", "elasticsearch", "elastic search"),
    _t("nosql", "NoSQL", "nosql"),
    _t("snowflake", "Snowflake", "=Snowflake"),
    _t("bigquery", "BigQuery", "bigquery", "big query"),
    _t("redshift", "Redshift", "redshift"),
    _t("databricks", "Databricks", "databricks"),
    _t("spark", "Apache Spark", "apache spark", "pyspark"),
    _t("hadoop", "Hadoop", "hadoop"),
    _t("kafka", "Kafka", "kafka", "apache kafka"),
    _t("airflow", "Airflow", "airflow", "apache airflow"),
    _t("dbt", "dbt", "dbt"),
    # --- cloud and devops
    _t("aws", "AWS", "aws", "amazon web services"),
    _t("azure", "Azure", "azure", "microsoft azure"),
    _t("gcp", "Google Cloud", "gcp", "google cloud", "google cloud platform"),
    _t("docker", "Docker", "docker"),
    _t("kubernetes", "Kubernetes", "kubernetes", "k8s"),
    _t("terraform", "Terraform", "terraform"),
    _t("ansible", "Ansible", "ansible"),
    _t("jenkins", "Jenkins", "jenkins"),
    _t("git", "Git", "git"),
    _t("github", "GitHub/GitLab", "github", "gitlab"),
    _t("ci_cd", "CI/CD", "ci/cd", "cicd", "ci cd", "continuous integration"),
    _t("linux", "Linux", "linux"),
    _t("iac", "Infrastructure as code", "=IaC", "infrastructure as code"),
    # --- web and application development
    _t("react", "React", "=React!to,quickly", "reactjs", "react.js"),
    _t("react_native", "React Native", "react native"),
    _t("angular", "Angular", "angular", "angularjs"),
    _t("vue", "Vue", "vue", "vue.js", "vuejs"),
    _t("nodejs", "Node.js", "node.js", "nodejs", "node js"),
    _t("django", "Django", "django"),
    _t("flask", "Flask", "=Flask"),
    _t("fastapi", "FastAPI", "fastapi"),
    _t("spring", "Spring", "spring boot", "spring framework"),
    _t("dotnet", ".NET", ".net", "asp.net", "dotnet"),
    _t("rails", "Ruby on Rails", "ruby on rails"),
    _t("html", "HTML", "html", "html5"),
    _t("css", "CSS", "css", "css3"),
    _t("rest_api", "REST APIs", "restful", "rest api", "rest apis", "=REST"),
    _t("graphql", "GraphQL", "graphql"),
    _t("microservices", "Microservices", "microservices", "microservice"),
    _t("android", "Android", "android"),
    _t("ios", "iOS", "=iOS"),
    # --- business systems, methods and engineering tools
    _t("jira", "Jira", "jira"),
    _t("salesforce", "Salesforce", "salesforce"),
    _t("sap", "SAP", "=SAP"),
    _t("agile", "Agile", "agile"),
    _t("scrum", "Scrum", "scrum"),
    _t("seo", "SEO", "seo", "search engine optimization", "search engine optimisation"),
    _t("crm", "CRM", "crm"),
    _t("erp", "ERP", "erp"),
    _t("six_sigma", "Six Sigma", "six sigma", "lean six sigma"),
    _t("pmp", "PMP", "=PMP"),
    _t("autocad", "AutoCAD", "autocad"),
    _t("cad", "CAD", "=CAD"),
    _t("plc", "PLC", "=PLC"),
    # --- soft skills (phrases only; a bare word like "team" is never matched)
    _s("communication", "Communication", "communication skills", "excellent communication", "strong communication",
       "verbal and written communication", "written and verbal communication", "written communication",
       "verbal communication"),
    _s("interpersonal", "Interpersonal skills", "interpersonal skills"),
    _s("teamwork", "Teamwork", "teamwork", "team player"),
    _s("leadership", "Leadership", "leadership skills", "leadership experience", "team leadership"),
    _s("problem_solving", "Problem solving", "problem solving", "problem-solving", "problem solver"),
    _s("analytical_thinking", "Analytical thinking", "analytical skills", "analytical thinking",
       "analytical mindset"),
    _s("critical_thinking", "Critical thinking", "critical thinking"),
    _s("time_management", "Time management", "time management"),
    _s("stakeholder_management", "Stakeholder management", "stakeholder management", "stakeholder engagement"),
    _s("attention_to_detail", "Attention to detail", "attention to detail", "detail-oriented", "detail oriented"),
    _s("adaptability", "Adaptability", "adaptability"),
    _s("presentation", "Presentation skills", "presentation skills"),
    _s("negotiation", "Negotiation", "negotiation skills", "negotiation"),
    _s("decision_making", "Decision making", "decision making", "decision-making"),
    _s("mentoring", "Mentoring", "mentoring", "mentorship"),
)

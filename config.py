from typing import List
from pydantic import BaseModel, Field
from langchain.output_parsers import PydanticOutputParser
from bs4 import BeautifulSoup

api_key = ""

chunk_size = 1500
overlap = 50

class CorrosionInhibitor(BaseModel):
    inhibitor_name: list = Field(description="Names of the corrosion inhibitors",
                                 example=["Inhibitor 1", "Inhibitor 2"])
    category_by_electrode_effect: list = Field(description="Categories by effect on electrode process",
                                               example=["Type 1", "Type 2"])
    category_by_film_formation: list = Field(description="Categories by type of protective film formed",
                                             example=["Type A", "Type B"])
    delta_Gads: list = Field(description="ΔGads values", example=["Value 1", "Value 2"])


class CorrosionMaterial(BaseModel):
    material_name: str = Field(description="Name of the corrosion material", example="Material X")
    composition: list = Field(description="Composition of the material", example=["Component A", "Component B"])


class CorrosionEnvironment(BaseModel):
    corrosive_medium: str = Field(description="Corrosive medium", example="H2SO4")
    medium_concentration: str = Field(description="Concentration of the medium", example="1M")
    environmental_temperature: str = Field(description="Environmental temperature", example="25°C")


class EfficiencyData(BaseModel):
    concentration: str = Field(description="The concentration of the inhibitor")
    efficiency: str = Field(description="The corrosion efficiency at this concentration")

class TestMethod(BaseModel):
    method_name: str = Field(description="The name of the test method")
    test_temperature: str = Field(description="The temperature at which the test was conducted")
    test_duration: str = Field(description="The duration of the test")
    data: List[EfficiencyData] = Field(description="A list of efficiency data for this method")

class InhibitorEfficiency(BaseModel):
    inhibitor_name: str = Field(description="The name of the corrosion inhibitor")
    test_methods: List[TestMethod] = Field(description="A list of test methods with associated efficiency data")

class InhibitorCorrosionEfficiency(BaseModel):
    efficiencies: List[InhibitorEfficiency] = Field(description="A list of inhibitors with their efficiencies")

# Example of simulated data filling
response = {
    'efficiencies': [
        {
            'inhibitor_name': 'MDYO',
            'test_methods': [
                {
                    'method_name': 'Weight Loss',
                    'test_temperature': 'Room Temperature',
                    'test_duration': '24 hours',
                    'data': [
                        {'concentration': '1.00 mM', 'efficiency': '88.72%'},
                        # ... Other data points
                    ]
                },
                # ... Other testing methods
            ]
        },
        {
            'inhibitor_name': 'DYCD',
            'test_methods': [
                {
                    'method_name': 'Electrochemical Impedance Spectroscopy',
                    'test_temperature': 'Room Temperature',
                    'test_duration': '1 hour',
                    'data': [
                        {'concentration': '0.10 mM', 'efficiency': '94.93%'},
                        # ... Other data points
                    ]
                },
                # ... Other testing methods
            ]
        },
    ]
}
# Use the Pydantic model to parse and validate data structures
model_instance = InhibitorCorrosionEfficiency.parse_obj(response)



tasks_list = [
    {
        #Corrosion inhibitor module extraction
        "task_name": "Corrosion inhibitor module extraction",
        "pydantic_object": CorrosionInhibitor,
        "top_n": 5,
        "search_query": "corrosion inhibitor details",
        "question_prompt": """Please extract details about corrosion inhibitors including their names, categories based on electrode process effect, protective film formation, and ΔGads values.

## Article Fragments

{paper_part}

## format_instructions

{format_instructions}""",
    },

    {
        #Corrosion material module extraction
        "task_name": "Corrosion material module extraction",
        "pydantic_object": CorrosionMaterial,
        "top_n": 5,
        "search_query": "corrosion material details",
        "question_prompt": """Please extract details about the corrosion material including its name and composition.
## Article Fragments

{paper_part}

## format_instructions

{format_instructions}""",
    },

    {
        #Corrosion environment module extraction
        "task_name": "Corrosion environment module extraction",
        "pydantic_object": CorrosionEnvironment,
        "top_n": 5,
        "search_query": "corrosion environment details",
        "question_prompt": """Please extract details about the corrosion environment including the corrosive medium, its concentration, and the environmental temperature.
## Article Fragments

{paper_part}

## format_instructions

{format_instructions}""",

    },

    {
        #Corrosion inhibitor's corrosion inhibition efficiency extraction
        "task_name": "Corrosion inhibitor efficiency extraction",
        "pydantic_object": InhibitorCorrosionEfficiency,
        "top_n": 5,
        "search_query": """inhibitor corrosion efficiency""",
        "question_prompt":
"""As a corrosion expert, analyze all tables in the provided article that detail the corrosion inhibition efficiency of different inhibitors. For each table, carefully match the concentration of each inhibitor, indicated in columns typically labeled 'C' (with units such as mM, ppm, or wt.%), with the corresponding inhibitory efficiency percentages, typically labeled 'IE%' or 'IEw (%)'. Exclude any 'Blanc' rows that indicate control samples without inhibitors. Ensure accurate alignment of concentration values from the 'C(mM)' column with efficiency values from the 'IEw (%)' column, and verify that all tables within the article are considered. Avoid confusing these values with different measurements, such as the corrosion rate indicated by 'Wcorr (mg cm−2 h−1)'.

## Article Fragments

{paper_part}

## format_instructions

{format_instructions}""",
    },

]


# Advanced Habit Tracker - Professional Edition

## Overview

A comprehensive habit tracking system built with **Streamlit** that combines behavioral psychology with advanced mathematical analytics. This application goes beyond simple habit tracking by applying **Linear Algebra**, **Probability Theory**, **Statistics**, and **Calculus** concepts to provide deep insights into habit formation patterns and predictive modeling.

## Features

### Core Functionality
- **Multi-Type Habits**: Daily and Weekly habit tracking with customizable parameters
- **Smart Point System**: Dynamic scoring with streak bonuses and difficulty multipliers  
- **Goal Management**: Set and track SMART goals with deadline monitoring
- **Achievement System**: Unlock achievements based on performance milestones
- **User Profiles**: Comprehensive user management with statistics and preferences

### Mathematical Analytics Engine

#### **Linear Algebra Applications**
- **Habit Completion Matrices**: Represent habit data as mathematical matrices (habits × days)
- **Correlation Analysis**: Calculate Pearson correlation coefficients between habit patterns
- **Cosine Similarity**: Measure similarity between habit vectors using dot product operations
- **Principal Component Analysis (PCA)**: Dimensionality reduction to identify key habit patterns
- **Vector Space Analysis**: Represent habits as vectors in multi-dimensional feature space
- **Matrix Operations**: Eigenvalue decomposition, matrix multiplication, and transformations

#### **Probability & Statistics**
- **Bernoulli Processes**: Model individual habit completion events
- **Binomial Distributions**: Predict completion counts over time periods
- **Geometric Distributions**: Analyze streak length patterns and continuation probabilities
- **Poisson Distributions**: Model frequency of streak occurrences
- **Hypothesis Testing**: Two-sample z-tests comparing habit performance
- **Confidence Intervals**: Wilson score intervals for robust probability estimates
- **Monte Carlo Simulations**: Random sampling for future performance predictions
- **Effect Size Analysis**: Cohen's h for measuring practical significance

#### **Calculus & Optimization**
- **Trend Analysis**: Calculate rates of change using derivative concepts
- **Optimization**: PCA employs eigenvalue optimization for dimension reduction
- **Integration**: Probability density functions and cumulative distributions
- **Gradient Analysis**: Performance momentum and trajectory calculations

##  Object-Oriented Programming Architecture

### Class Hierarchy & Design Patterns

#### **Abstract Base Class Pattern**
```python
class BaseHabit(ABC):
    """Abstract base class defining habit interface"""
    @abstractmethod
    def can_complete_today(self) -> bool
    @abstractmethod  
    def mark_complete(self, notes: str = "") -> Tuple[bool, str, int]
    @abstractmethod
    def get_current_streak(self) -> int
    @abstractmethod
    def get_completion_rate(self, days: int = 30) -> float
```

#### **Concrete Implementations**
- **`DailyHabit`**: Implements daily completion logic with consecutive day streaks
- **`WeeklyHabit`**: Implements weekly target-based completion with flexible scheduling

#### **Composition & Aggregation**
- **`UserProfile`**: Aggregates multiple `BaseHabit` instances
- **`HabitGoal`**: Composed within habits for target management
- **`CompletionRecord`**: Value objects storing completion history

#### **Enum Pattern**
```python
class HabitDifficulty(Enum):
    EASY = ("Easy", 1, "🟢")
    MEDIUM = ("Medium", 2, "🟡") 
    HARD = ("Hard", 3, "🔴")
    EXTREME = ("Extreme", 5, "🟣")
```

#### **Data Classes & Value Objects**
```python
@dataclass
class HabitGoal:
    target_streak: int
    target_completions: int
    deadline: Optional[datetime] = None
    reward: Optional[str] = None
```

### **Analytics Classes (Single Responsibility Principle)**
- **`LinearAlgebraAnalytics`**: Matrix operations and vector analysis
- **`StatisticalAnalytics`**: Probability distributions and hypothesis testing  
- **`PredictiveModeling`**: Machine learning and forecasting algorithms

## Mathematical Foundations

### Linear Algebra Applications

#### **Habit Matrix Representation**
Convert habit completion data into mathematical matrices for analysis:
```
H = [h₁₁ h₁₂ ... h₁ₙ]  where hᵢⱼ = {1 if habit i completed on day j
    [h₂₁ h₂₂ ... h₂ₙ]                 {0 otherwise
    [...  ...  ... ...]
    [hₘ₁ hₘ₂ ... hₘₙ]
```

#### **Correlation Matrix**
Calculate relationships between habits using Pearson correlation:
```
R = (H - μ)ᵀ(H - μ) / (n-1)σ₁σ₂
```

#### **Principal Component Analysis**
Find principal components that explain maximum variance:
```
C = XᵀX  (covariance matrix)
Cv = λv   (eigenvalue problem)
```

#### **Vector Similarity**
Measure habit pattern similarity using cosine similarity:
```
similarity = (A·B) / (||A|| ||B||)
```

### Probability & Statistics

#### **Completion Probability Model**
Model habit completion as Bernoulli process:
```
P(success) = p
P(failure) = 1-p
E[completions] = n×p (over n trials)
Var[completions] = n×p×(1-p)
```

#### **Streak Length Distribution**
Geometric distribution for streak analysis:
```
P(streak = k) = p^k × (1-p)  
E[streak length] = p/(1-p)
```

#### **Hypothesis Testing**
Compare two habit completion rates:
```
H₀: p₁ = p₂
H₁: p₁ ≠ p₂
z = (p̂₁ - p̂₂) / SE_pooled
```

#### **Monte Carlo Simulation**
Generate random samples for prediction:
```python
for simulation in range(n_simulations):
    daily_results = np.random.binomial(1, p_success, days)
    max_streak = calculate_max_streak(daily_results)
```

### Calculus Applications

#### **Rate of Change Analysis**
Calculate habit performance trends:
```
trend = d(completion_rate)/dt ≈ Δ(completion_rate)/Δt
```

#### **Optimization in PCA**
Maximize variance captured by principal components:
```
max Σᵢ var(Xvᵢ) subject to ||vᵢ|| = 1
```

#### **Probability Density Functions**
Integrate over probability distributions:
```
P(a ≤ X ≤ b) = ∫ₐᵇ f(x)dx
```

## Analytics Features

### **Interactive Dashboards**
- Real-time habit performance metrics
- Dynamic visualizations with Plotly
- Correlation heatmaps and trend analysis
- PCA variance explanation charts

### **Predictive Modeling**
- **Basic Probability Model**: Historical completion rate
- **Streak-Adjusted Model**: Momentum-based predictions  
- **Trend-Adjusted Model**: Recent performance weighting
- **Confidence Intervals**: Statistical uncertainty quantification

### **Statistical Testing**
- Compare habit performance with rigorous statistical methods
- Effect size calculations for practical significance
- Multiple model comparison and validation

## Installation & Setup

### Prerequisites
```bash
Python 3.8+
pip install streamlit pandas plotly numpy scipy scikit-learn
```

### Dependencies
```bash
pip install streamlit pandas plotly numpy scipy scikit-learn
```

### Running the Application
```bash
streamlit run habit_tracker_app.py
```

## User Interface

### **Navigation Structure**
- **Dashboard**: Overview of all habits and quick actions
- **Add Habit**: Create new habits with customization options  
- **Complete Habits**: Mark daily completions with notes
- **Analytics**: Basic charts and performance metrics
- **Mathematical Analytics**: Linear algebra and matrix analysis
- **Statistical Analysis**: Probability theory and hypothesis testing
- **Predictive Modeling**: AI-powered future performance forecasting
- **Goals**: Set and track SMART habit goals
- **Profile**: User statistics and achievement tracking
- **Settings**: Preferences and data management

### **Mathematical Analytics Pages**

#### **Habit Matrix Analysis**
- Visualize completion patterns as mathematical matrices
- Calculate matrix properties (density, rank, eigenvalues)
- Interactive heatmaps with temporal analysis

#### **Correlation & Similarity**
- Pearson correlation coefficient calculations
- Cosine similarity for pattern matching
- Network graphs showing habit relationships

#### **Principal Component Analysis**
- Dimensionality reduction visualization
- Explained variance ratio analysis  
- Component loading interpretation

#### **Vector Space Analysis**
- Multi-dimensional habit representation
- Vector magnitude calculations (habit strength)
- Angular analysis between habit vectors

## Advanced Features

### **Goal Setting & Tracking**
- SMART goal framework implementation
- Progress tracking with mathematical precision
- Deadline management and achievement prediction

### **Achievement System**
- Tiered achievements based on statistical milestones
- Point-based progression with exponential leveling
- Social comparison and ranking systems

### **Data Export & Analysis**
- JSON export for external analysis
- Statistical report generation
- Integration capabilities for research applications

## Research Applications

This system can be used for:
- **Behavioral Psychology Research**: Quantitative habit formation analysis
- **Mathematical Modeling**: Testing theoretical models with real data
- **Machine Learning**: Training datasets for habit prediction algorithms
- **Statistical Analysis**: Hypothesis testing in behavioral science
- **Data Science Education**: Real-world application of mathematical concepts

## Contributing

Contributions welcome in areas of:
- Advanced statistical models (Bayesian inference, time series analysis)
- Machine learning algorithms (neural networks, reinforcement learning)
- Additional mathematical concepts (differential equations, optimization theory)
- User interface improvements and accessibility features

## Technical Notes

### **Performance Considerations**
- Matrix operations optimized using NumPy vectorization
- Statistical calculations use SciPy's optimized implementations
- Caching strategies for expensive computations (PCA, Monte Carlo)

### **Numerical Stability**
- Robust correlation calculations handling edge cases
- Numerical precision management in probability calculations
- Error handling for degenerate matrix operations

### **Scalability**
- Efficient algorithms for large habit datasets
- Memory-conscious matrix operations
- Streaming statistics for real-time updates

---

**Note**: This application demonstrates practical applications of advanced mathematics in software development, making complex concepts accessible through interactive visualization and real-world habit tracking scenarios.

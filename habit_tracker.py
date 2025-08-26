#!/usr/bin/env python3
"""
Advanced Habit Tracker - Streamlit Web Application with Mathematical Analytics
A comprehensive habit tracking system with Linear Algebra & Statistics integration
Features: Matrix operations, Probability models, Statistical analysis, Predictive modeling

REQUIRED DEPENDENCIES:
pip install streamlit pandas plotly numpy scipy scikit-learn

Run with: streamlit run habit_tracker_app.py
"""

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime, timedelta
from enum import Enum
import json
import hashlib
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass
import statistics
from abc import ABC, abstractmethod
import numpy as np
from scipy import stats
from scipy.stats import norm, poisson, chi2_contingency
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.metrics.pairwise import cosine_similarity
import warnings
warnings.filterwarnings('ignore')

# ========================= ENUMS AND DATA CLASSES =========================

class HabitDifficulty(Enum):
    """Enum for habit difficulty levels"""
    EASY = ("Easy", 1, "🟢")
    MEDIUM = ("Medium", 2, "🟡") 
    HARD = ("Hard", 3, "🔴")
    EXTREME = ("Extreme", 5, "🟣")
    
    def __init__(self, label: str, points: int, icon: str):
        self.label = label
        self.points = points
        self.icon = icon

class HabitCategory(Enum):
    """Enum for habit categories"""
    HEALTH = ("Health & Fitness", "💪")
    LEARNING = ("Learning & Growth", "📚")
    PRODUCTIVITY = ("Productivity", "⚡")
    MINDFULNESS = ("Mindfulness", "🧘")
    SOCIAL = ("Social & Relationships", "👥")
    CREATIVITY = ("Creativity", "🎨")
    FINANCE = ("Finance", "💰")
    CUSTOM = ("Custom", "⭐")
    
    def __init__(self, label: str, icon: str):
        self.label = label
        self.icon = icon

@dataclass
class HabitGoal:
    """Data class for habit goals"""
    target_streak: int
    target_completions: int
    deadline: Optional[datetime] = None
    reward: Optional[str] = None

@dataclass
class CompletionRecord:
    """Data class for habit completion records"""
    date: str
    points_earned: int
    notes: str = ""

# ========================= HABIT CLASSES =========================

class BaseHabit(ABC):
    """Abstract base class for all habit types"""
    
    def __init__(self, name: str, category: HabitCategory, difficulty: HabitDifficulty):
        self._name = name
        self._category = category
        self._difficulty = difficulty
        self._creation_date = datetime.now()
        self._completion_history: List[CompletionRecord] = []
        self._total_points = 0
        self._goal: Optional[HabitGoal] = None
        self._notes = ""
        self._is_active = True
    
    @property
    def name(self) -> str:
        return self._name
    
    @property
    def category(self) -> HabitCategory:
        return self._category
    
    @property
    def difficulty(self) -> HabitDifficulty:
        return self._difficulty
    
    @property
    def total_points(self) -> int:
        return self._total_points
    
    @property
    def goal(self) -> Optional[HabitGoal]:
        return self._goal
    
    @goal.setter
    def goal(self, goal: HabitGoal):
        self._goal = goal
    
    @abstractmethod
    def can_complete_today(self) -> bool:
        """Check if habit can be completed today"""
        pass
    
    @abstractmethod
    def mark_complete(self, notes: str = "") -> Tuple[bool, str, int]:
        """Mark habit as complete - returns (success, message, points)"""
        pass
    
    @abstractmethod
    def get_current_streak(self) -> int:
        """Get current streak for this habit type"""
        pass
    
    @abstractmethod
    def get_completion_rate(self, days: int = 30) -> float:
        """Get completion rate over specified days"""
        pass
    
    def add_completion_record(self, points: int, notes: str = ""):
        """Add a completion record"""
        record = CompletionRecord(
            date=datetime.now().strftime("%Y-%m-%d"),
            points_earned=points,
            notes=notes
        )
        self._completion_history.append(record)
        self._total_points += points
    
    def set_goal(self, target_streak: int, target_completions: int, 
                 deadline: Optional[datetime] = None, reward: Optional[str] = None):
        """Set a goal for this habit"""
        self._goal = HabitGoal(target_streak, target_completions, deadline, reward)
    
    def get_goal_progress(self) -> Dict[str, Any]:
        """Get progress towards goal"""
        if not self._goal:
            return {"has_goal": False}
        
        current_streak = self.get_current_streak()
        total_completions = len(self._completion_history)
        
        return {
            "has_goal": True,
            "streak_progress": min(100, (current_streak / self._goal.target_streak) * 100) if self._goal.target_streak > 0 else 100,
            "completion_progress": min(100, (total_completions / self._goal.target_completions) * 100) if self._goal.target_completions > 0 else 100,
            "streak_achieved": current_streak >= self._goal.target_streak,
            "completions_achieved": total_completions >= self._goal.target_completions,
            "deadline": self._goal.deadline,
            "reward": self._goal.reward
        }

class DailyHabit(BaseHabit):
    """Daily habit implementation"""
    
    def can_complete_today(self) -> bool:
        """Daily habits can always be completed if not already done today"""
        today = datetime.now().strftime("%Y-%m-%d")
        return not any(record.date == today for record in self._completion_history)
    
    def mark_complete(self, notes: str = "") -> Tuple[bool, str, int]:
        """Mark daily habit as complete"""
        if not self.can_complete_today():
            return False, f"'{self._name}' already completed today!", 0
        
        # Calculate points with streak bonus
        base_points = self._difficulty.points
        streak = self.get_current_streak()
        
        # Streak bonus every 7 days
        streak_multiplier = 1.0 + (streak // 7) * 0.1
        points = int(base_points * streak_multiplier)
        
        self.add_completion_record(points, notes)
        
        new_streak = self.get_current_streak()
        return True, f"🎉 '{self._name}' completed! +{points} points | Streak: {new_streak} days", points
    
    def get_current_streak(self) -> int:
        """Calculate current daily streak"""
        if not self._completion_history:
            return 0
        
        # Sort records by date (newest first)
        sorted_records = sorted(self._completion_history, key=lambda x: x.date, reverse=True)
        
        streak = 0
        current_date = datetime.now().date()
        
        for record in sorted_records:
            record_date = datetime.strptime(record.date, "%Y-%m-%d").date()
            expected_date = current_date - timedelta(days=streak)
            
            if record_date == expected_date:
                streak += 1
            elif record_date == expected_date - timedelta(days=1) and streak == 0:
                # Allow yesterday if no completion today yet
                streak += 1
                current_date = record_date
            else:
                break
        
        return streak
    
    def get_completion_rate(self, days: int = 30) -> float:
        """Get completion rate over specified days"""
        end_date = datetime.now().date()
        start_date = end_date - timedelta(days=days-1)
        
        completed_days = set()
        for record in self._completion_history:
            record_date = datetime.strptime(record.date, "%Y-%m-%d").date()
            if start_date <= record_date <= end_date:
                completed_days.add(record_date)
        
        return len(completed_days) / days * 100

class WeeklyHabit(BaseHabit):
    """Weekly habit implementation"""
    
    def __init__(self, name: str, category: HabitCategory = HabitCategory.CUSTOM,
                 difficulty: HabitDifficulty = HabitDifficulty.MEDIUM, target_days: int = 1):
        super().__init__(name, category, difficulty)
        self._target_days = target_days  # How many days per week
    
    def can_complete_today(self) -> bool:
        """Check if can complete today based on weekly target"""
        week_start = self._get_week_start()
        week_completions = self._get_week_completions(week_start)
        today = datetime.now().strftime("%Y-%m-%d")
        
        # Can complete if haven't done today and haven't reached weekly target
        already_today = any(record.date == today for record in self._completion_history)
        return not already_today and len(week_completions) < self._target_days
    
    def mark_complete(self, notes: str = "") -> Tuple[bool, str, int]:
        """Mark weekly habit as complete"""
        if not self.can_complete_today():
            today_done = any(record.date == datetime.now().strftime("%Y-%m-%d") for record in self._completion_history)
            if today_done:
                return False, f"'{self._name}' already completed today!", 0
            else:
                return False, f"'{self._name}' weekly target already reached!", 0
        
        base_points = self._difficulty.points * 2  # Weekly habits worth more
        streak = self.get_current_streak()
        streak_multiplier = 1.0 + (streak // 4) * 0.15  # Bonus every 4 weeks
        points = int(base_points * streak_multiplier)
        
        self.add_completion_record(points, notes)
        
        week_completions = self._get_week_completions(self._get_week_start())
        return True, f"🎉 '{self._name}' completed! +{points} points | This week: {len(week_completions)}/{self._target_days}", points
    
    def get_current_streak(self) -> int:
        """Calculate current weekly streak"""
        if not self._completion_history:
            return 0
        
        streak = 0
        current_week_start = self._get_week_start()
        
        while True:
            week_start = current_week_start - timedelta(weeks=streak)
            week_completions = self._get_week_completions(week_start)
            
            if len(week_completions) >= self._target_days:
                streak += 1
            else:
                break
        
        return streak
    
    def get_completion_rate(self, days: int = 30) -> float:
        """Get weekly completion rate"""
        weeks = days // 7
        if weeks == 0:
            weeks = 1
        
        completed_weeks = 0
        for i in range(weeks):
            week_start = self._get_week_start() - timedelta(weeks=i)
            week_completions = self._get_week_completions(week_start)
            if len(week_completions) >= self._target_days:
                completed_weeks += 1
        
        return completed_weeks / weeks * 100
    
    def _get_week_start(self) -> datetime:
        """Get start of current week (Monday)"""
        today = datetime.now()
        days_since_monday = today.weekday()
        week_start = today - timedelta(days=days_since_monday)
        return week_start.replace(hour=0, minute=0, second=0, microsecond=0)
    
    def _get_week_completions(self, week_start: datetime) -> List[CompletionRecord]:
        """Get completions for a specific week"""
        week_end = week_start + timedelta(days=6, hours=23, minutes=59, seconds=59)
        week_completions = []
        
        for record in self._completion_history:
            record_date = datetime.strptime(record.date, "%Y-%m-%d")
            if week_start <= record_date <= week_end:
                week_completions.append(record)
        
        return week_completions

# ========================= USER PROFILE =========================

class UserProfile:
    """Enhanced user profile with statistics and achievements"""
    
    def __init__(self, username: str, email: str = "", full_name: str = ""):
        self._username = username
        self._email = email
        self._full_name = full_name or username
        self._habits: List[BaseHabit] = []
        self._creation_date = datetime.now()
        self._total_points = 0
        self._level = 1
        self._achievements: List[str] = []
        self._preferences = {
            "notification_time": "09:00",
            "weekly_goal": 50,  # points per week
            "favorite_categories": []
        }
    
    @property
    def username(self) -> str:
        return self._username
    
    @property
    def total_points(self) -> int:
        return sum(habit.total_points for habit in self._habits)
    
    @property
    def level(self) -> int:
        # Level up every 100 points
        return max(1, self.total_points // 100)
    
    @property
    def habits(self) -> List[BaseHabit]:
        return self._habits.copy()
    
    def add_habit(self, habit: BaseHabit) -> bool:
        """Add a habit to user's profile"""
        if any(h.name.lower() == habit.name.lower() for h in self._habits):
            return False
        
        self._habits.append(habit)
        return True
    
    def remove_habit(self, habit_name: str) -> bool:
        """Remove a habit from user's profile"""
        for i, habit in enumerate(self._habits):
            if habit.name.lower() == habit_name.lower():
                self._habits.pop(i)
                return True
        return False
    
    def get_habit(self, habit_name: str) -> Optional[BaseHabit]:
        """Get a habit by name"""
        for habit in self._habits:
            if habit.name.lower() == habit_name.lower():
                return habit
        return None
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get comprehensive user statistics"""
        if not self._habits:
            return {"message": "No habits to analyze"}
        
        total_habits = len(self._habits)
        active_habits = len([h for h in self._habits if h._is_active])
        
        # Completion rates
        completion_rates = [habit.get_completion_rate() for habit in self._habits]
        avg_completion_rate = statistics.mean(completion_rates) if completion_rates else 0
        
        # Streaks
        current_streaks = [habit.get_current_streak() for habit in self._habits]
        max_streak = max(current_streaks) if current_streaks else 0
        avg_streak = statistics.mean(current_streaks) if current_streaks else 0
        
        # Points by category
        category_points = {}
        for habit in self._habits:
            cat = habit.category.label
            category_points[cat] = category_points.get(cat, 0) + habit.total_points
        
        # Recent activity
        all_records = []
        for habit in self._habits:
            for record in habit._completion_history:
                all_records.append((record.date, habit.name, record.points_earned))
        
        recent_records = sorted(all_records, key=lambda x: x[0], reverse=True)[:10]
        
        return {
            "total_habits": total_habits,
            "active_habits": active_habits,
            "total_points": self.total_points,
            "current_level": self.level,
            "avg_completion_rate": round(avg_completion_rate, 1),
            "max_streak": max_streak,
            "avg_streak": round(avg_streak, 1),
            "category_breakdown": category_points,
            "recent_activity": recent_records,
            "achievements": self._achievements
        }
    
    def check_achievements(self):
        """Check and award achievements"""
        achievements = []
        
        # Point-based achievements (more achievable thresholds)
        points = self.total_points
        if points >= 1 and "First Steps" not in self._achievements:
            achievements.append("First Steps")
        if points >= 10 and "Getting Started" not in self._achievements:
            achievements.append("Getting Started")
        if points >= 50 and "Point Collector" not in self._achievements:
            achievements.append("Point Collector")
        if points >= 100 and "Century Club" not in self._achievements:
            achievements.append("Century Club")
        if points >= 500 and "Point Master" not in self._achievements:
            achievements.append("Point Master")
        if points >= 1000 and "Elite Tracker" not in self._achievements:
            achievements.append("Elite Tracker")
        
        # Streak achievements (more achievable thresholds)
        max_streak = max([habit.get_current_streak() for habit in self._habits] + [0])
        if max_streak >= 1 and "Day One" not in self._achievements:
            achievements.append("Day One")
        if max_streak >= 3 and "Three Day Hero" not in self._achievements:
            achievements.append("Three Day Hero")
        if max_streak >= 7 and "Week Warrior" not in self._achievements:
            achievements.append("Week Warrior")
        if max_streak >= 30 and "Month Master" not in self._achievements:
            achievements.append("Month Master")
        if max_streak >= 100 and "Streak Legend" not in self._achievements:
            achievements.append("Streak Legend")
        
        # Habit count achievements (more achievable thresholds)
        habit_count = len(self._habits)
        if habit_count >= 1 and "Habit Beginner" not in self._achievements:
            achievements.append("Habit Beginner")
        if habit_count >= 3 and "Routine Starter" not in self._achievements:
            achievements.append("Routine Starter")
        if habit_count >= 5 and "Habit Collector" not in self._achievements:
            achievements.append("Habit Collector")
        if habit_count >= 10 and "Routine Builder" not in self._achievements:
            achievements.append("Routine Builder")
        
        self._achievements.extend(achievements)
        return achievements

# ========================= MATHEMATICAL ANALYTICS =========================

class LinearAlgebraAnalytics:
    """
    Linear Algebra concepts applied to habit tracking
    Features: Matrix operations, PCA, vector analysis, similarity metrics
    """
    
    @staticmethod
    def create_habit_matrix(user: 'UserProfile', days: int = 30) -> np.ndarray:
        """Create habit completion matrix (habits x days)"""
        if not user.habits:
            return np.array([])
        
        end_date = datetime.now().date()
        date_range = [(end_date - timedelta(days=i)) for i in range(days-1, -1, -1)]
        
        # Create matrix: rows = habits, columns = days
        matrix = np.zeros((len(user.habits), days))
        
        for i, habit in enumerate(user.habits):
            completion_dates = {datetime.strptime(record.date, "%Y-%m-%d").date() 
                              for record in habit._completion_history}
            
            for j, date in enumerate(date_range):
                matrix[i, j] = 1 if date in completion_dates else 0
        
        return matrix
    
    @staticmethod
    def habit_correlation_matrix(user: 'UserProfile', days: int = 30) -> np.ndarray:
        """Calculate correlation matrix between habits"""
        matrix = LinearAlgebraAnalytics.create_habit_matrix(user, days)
        if matrix.size == 0 or matrix.shape[0] < 2:
            return np.array([])
        
        # Calculate correlation matrix
        correlation_matrix = np.corrcoef(matrix)
        
        # Handle NaN values (when a habit has no variance)
        correlation_matrix = np.nan_to_num(correlation_matrix, nan=0.0)
        
        return correlation_matrix
    
    @staticmethod
    def habit_similarity_cosine(user: 'UserProfile', days: int = 30) -> np.ndarray:
        """Calculate cosine similarity between habit patterns"""
        matrix = LinearAlgebraAnalytics.create_habit_matrix(user, days)
        if matrix.size == 0:
            return np.array([])
        
        # Calculate cosine similarity
        similarity_matrix = cosine_similarity(matrix)
        return similarity_matrix
    
    @staticmethod
    def principal_component_analysis(user: 'UserProfile', days: int = 30) -> Dict[str, Any]:
        """Perform PCA on habit completion patterns"""
        matrix = LinearAlgebraAnalytics.create_habit_matrix(user, days)
        if matrix.size == 0 or matrix.shape[0] < 2:
            return {"error": "Insufficient data for PCA"}
        
        # Standardize the data
        scaler = StandardScaler()
        matrix_scaled = scaler.fit_transform(matrix.T).T  # Transpose for proper scaling
        
        # Perform PCA
        pca = PCA()
        pca_result = pca.fit_transform(matrix_scaled.T)
        
        return {
            "explained_variance_ratio": pca.explained_variance_ratio_,
            "cumulative_variance": np.cumsum(pca.explained_variance_ratio_),
            "components": pca.components_,
            "transformed_data": pca_result,
            "n_components": len(pca.explained_variance_ratio_)
        }
    
    @staticmethod
    def habit_vector_analysis(user: 'UserProfile') -> Dict[str, Any]:
        """Analyze habits as vectors in multi-dimensional space"""
        if not user.habits:
            return {"error": "No habits to analyze"}
        
        # Create feature vectors for each habit
        vectors = []
        habit_names = []
        
        for habit in user.habits:
            vector = [
                habit.difficulty.points,  # Difficulty dimension
                habit.get_completion_rate(),  # Completion rate dimension
                habit.get_current_streak(),  # Streak dimension
                habit.total_points,  # Points dimension
                len(habit._completion_history)  # Frequency dimension
            ]
            vectors.append(vector)
            habit_names.append(habit.name)
        
        vectors = np.array(vectors)
        
        # Calculate vector magnitudes
        magnitudes = np.linalg.norm(vectors, axis=1)
        
        # Calculate angles between vectors (if more than one habit)
        angles = {}
        if len(vectors) > 1:
            for i in range(len(vectors)):
                for j in range(i+1, len(vectors)):
                    cos_angle = np.dot(vectors[i], vectors[j]) / (magnitudes[i] * magnitudes[j])
                    cos_angle = np.clip(cos_angle, -1.0, 1.0)  # Handle numerical errors
                    angle = np.arccos(cos_angle) * 180 / np.pi
                    angles[f"{habit_names[i]} vs {habit_names[j]}"] = angle
        
        return {
            "vectors": vectors,
            "habit_names": habit_names,
            "magnitudes": magnitudes,
            "angles": angles,
            "feature_dimensions": ["Difficulty", "Completion Rate", "Streak", "Points", "Frequency"]
        }

class StatisticalAnalytics:
    """
    Probability & Statistics concepts applied to habit tracking
    Features: Distributions, hypothesis testing, confidence intervals, predictions
    """
    
    @staticmethod
    def completion_probability_analysis(habit: BaseHabit, days: int = 30) -> Dict[str, Any]:
        """Analyze completion probability using Bernoulli/Binomial distribution"""
        completion_rate = habit.get_completion_rate(days) / 100
        
        # Bernoulli distribution parameters
        p_success = completion_rate
        p_failure = 1 - completion_rate
        
        # Binomial distribution for multiple trials
        n_trials = days
        expected_completions = n_trials * p_success
        variance = n_trials * p_success * p_failure
        std_dev = np.sqrt(variance)
        
        # Confidence interval for completion rate
        if len(habit._completion_history) > 0:
            n = min(days, len(habit._completion_history))
            successes = len([r for r in habit._completion_history[-n:]])
            
            # Wilson score interval (better for small samples)
            z = 1.96  # 95% confidence
            p_hat = successes / n if n > 0 else 0
            
            denominator = 1 + z**2 / n
            center = (p_hat + z**2 / (2*n)) / denominator
            margin = z * np.sqrt((p_hat * (1-p_hat) + z**2 / (4*n)) / n) / denominator
            
            ci_lower = max(0, center - margin)
            ci_upper = min(1, center + margin)
        else:
            ci_lower, ci_upper = 0, 1
        
        return {
            "probability_success": p_success,
            "probability_failure": p_failure,
            "expected_completions_30_days": expected_completions,
            "variance": variance,
            "standard_deviation": std_dev,
            "confidence_interval_95": (ci_lower, ci_upper),
            "binomial_pmf": {
                "n": n_trials,
                "p": p_success,
                "mean": expected_completions,
                "variance": variance
            }
        }
    
    @staticmethod
    def streak_distribution_analysis(habit: BaseHabit) -> Dict[str, Any]:
        """Analyze streak patterns using geometric and Poisson distributions"""
        if not habit._completion_history:
            return {"error": "No completion history"}
        
        # Calculate all historical streaks
        streaks = StatisticalAnalytics._calculate_all_streaks(habit)
        
        if not streaks:
            return {"error": "No streaks found"}
        
        # Descriptive statistics
        mean_streak = np.mean(streaks)
        median_streak = np.median(streaks)
        std_streak = np.std(streaks)
        max_streak = np.max(streaks)
        min_streak = np.min(streaks)
        
        # Fit to geometric distribution (for streak length modeling)
        p_continue = habit.get_completion_rate() / 100
        geometric_mean = 1 / (1 - p_continue) if p_continue < 1 else float('inf')
        
        # Fit to Poisson distribution (for streak frequency)
        lambda_param = np.mean(streaks) if streaks else 0
        
        # Probability of achieving certain streak lengths
        streak_probabilities = {}
        for target in [7, 14, 30, 60, 100]:
            if p_continue < 1:
                prob = p_continue ** target
                streak_probabilities[f"{target}_days"] = prob
        
        return {
            "descriptive_stats": {
                "mean": mean_streak,
                "median": median_streak,
                "std": std_streak,
                "min": min_streak,
                "max": max_streak,
                "count": len(streaks)
            },
            "geometric_distribution": {
                "p_continue": p_continue,
                "expected_streak_length": geometric_mean
            },
            "poisson_distribution": {
                "lambda": lambda_param,
                "expected_streaks_per_period": lambda_param
            },
            "streak_probabilities": streak_probabilities,
            "all_streaks": streaks
        }
    
    @staticmethod
    def _calculate_all_streaks(habit: BaseHabit) -> List[int]:
        """Calculate all streak lengths throughout habit history"""
        if not habit._completion_history:
            return []
        
        # Sort completion dates
        dates = sorted([datetime.strptime(record.date, "%Y-%m-%d").date() 
                       for record in habit._completion_history])
        
        streaks = []
        current_streak = 1
        
        for i in range(1, len(dates)):
            if dates[i] == dates[i-1] + timedelta(days=1):
                current_streak += 1
            else:
                streaks.append(current_streak)
                current_streak = 1
        
        if dates:  # Add the final streak
            streaks.append(current_streak)
        
        return streaks
    
    @staticmethod
    def hypothesis_testing(user: 'UserProfile', habit1_name: str, habit2_name: str) -> Dict[str, Any]:
        """Perform statistical hypothesis testing between two habits"""
        habit1 = user.get_habit(habit1_name)
        habit2 = user.get_habit(habit2_name)
        
        if not habit1 or not habit2:
            return {"error": "One or both habits not found"}
        
        # Get completion rates
        rate1 = habit1.get_completion_rate() / 100
        rate2 = habit2.get_completion_rate() / 100
        
        # Sample sizes
        n1 = len(habit1._completion_history)
        n2 = len(habit2._completion_history)
        
        if n1 < 2 or n2 < 2:
            return {"error": "Insufficient data for statistical testing"}
        
        # Two-sample z-test for proportions
        p_pool = (rate1 * n1 + rate2 * n2) / (n1 + n2)
        se = np.sqrt(p_pool * (1 - p_pool) * (1/n1 + 1/n2))
        
        if se == 0:
            z_stat = 0
            p_value = 1.0
        else:
            z_stat = (rate1 - rate2) / se
            p_value = 2 * (1 - stats.norm.cdf(abs(z_stat)))
        
        # Effect size (Cohen's h)
        h = 2 * (np.arcsin(np.sqrt(rate1)) - np.arcsin(np.sqrt(rate2)))
        
        return {
            "hypothesis": f"H0: {habit1_name} and {habit2_name} have equal completion rates",
            "alternative": f"H1: {habit1_name} and {habit2_name} have different completion rates",
            "test_statistic": z_stat,
            "p_value": p_value,
            "alpha": 0.05,
            "significant": p_value < 0.05,
            "effect_size_h": h,
            "sample_sizes": {"habit1": n1, "habit2": n2},
            "completion_rates": {"habit1": rate1, "habit2": rate2},
            "interpretation": "Significant difference" if p_value < 0.05 else "No significant difference"
        }
    
    @staticmethod
    def monte_carlo_streak_simulation(habit: BaseHabit, days: int = 365, simulations: int = 1000) -> Dict[str, Any]:
        """Monte Carlo simulation for future streak predictions"""
        p_success = habit.get_completion_rate() / 100
        
        if p_success == 0:
            return {"error": "No completion history for simulation"}
        
        max_streaks = []
        total_completions = []
        
        for _ in range(simulations):
            # Simulate daily completions
            daily_results = np.random.binomial(1, p_success, days)
            
            # Calculate streaks in this simulation
            current_streak = 0
            max_streak = 0
            
            for completed in daily_results:
                if completed:
                    current_streak += 1
                    max_streak = max(max_streak, current_streak)
                else:
                    current_streak = 0
            
            max_streaks.append(max_streak)
            total_completions.append(np.sum(daily_results))
        
        # Analysis of simulation results
        return {
            "simulation_params": {
                "days": days,
                "simulations": simulations,
                "success_probability": p_success
            },
            "max_streak_stats": {
                "mean": np.mean(max_streaks),
                "median": np.median(max_streaks),
                "std": np.std(max_streaks),
                "min": np.min(max_streaks),
                "max": np.max(max_streaks),
                "percentiles": {
                    "25th": np.percentile(max_streaks, 25),
                    "75th": np.percentile(max_streaks, 75),
                    "90th": np.percentile(max_streaks, 90),
                    "95th": np.percentile(max_streaks, 95)
                }
            },
            "completion_stats": {
                "mean": np.mean(total_completions),
                "std": np.std(total_completions),
                "expected": days * p_success
            },
            "probabilities": {
                "streak_7_plus": np.mean([s >= 7 for s in max_streaks]),
                "streak_30_plus": np.mean([s >= 30 for s in max_streaks]),
                "streak_100_plus": np.mean([s >= 100 for s in max_streaks])
            }
        }

class PredictiveModeling:
    """
    Predictive analytics for habit success and user behavior
    """
    
    @staticmethod
    def predict_habit_success(habit: BaseHabit, future_days: int = 30) -> Dict[str, Any]:
        """Predict future habit completion using various models"""
        if not habit._completion_history:
            return {"error": "No history for prediction"}
        
        completion_rate = habit.get_completion_rate() / 100
        current_streak = habit.get_current_streak()
        
        # Simple probability model
        basic_prediction = completion_rate
        
        # Streak-adjusted prediction (momentum effect)
        streak_factor = min(1.2, 1 + (current_streak * 0.01))  # Max 20% boost
        streak_adjusted = min(1.0, basic_prediction * streak_factor)
        
        # Trend analysis (simple linear trend)
        if len(habit._completion_history) >= 7:
            recent_dates = [datetime.strptime(r.date, "%Y-%m-%d").date() 
                          for r in habit._completion_history[-7:]]
            trend_slope = len(recent_dates) / 7  # Simplistic trend
            trend_adjusted = min(1.0, max(0.0, basic_prediction + (trend_slope - 1) * 0.1))
        else:
            trend_adjusted = basic_prediction
        
        # Expected outcomes
        predictions = {
            "basic_model": {
                "probability": basic_prediction,
                "expected_completions": future_days * basic_prediction
            },
            "streak_adjusted_model": {
                "probability": streak_adjusted,
                "expected_completions": future_days * streak_adjusted,
                "streak_factor": streak_factor
            },
            "trend_adjusted_model": {
                "probability": trend_adjusted,
                "expected_completions": future_days * trend_adjusted
            }
        }
        
        # Confidence intervals for predictions
        n_history = len(habit._completion_history)
        if n_history > 0:
            se = np.sqrt(basic_prediction * (1 - basic_prediction) / n_history)
            margin = 1.96 * se
            ci_lower = max(0, basic_prediction - margin)
            ci_upper = min(1, basic_prediction + margin)
            
            predictions["confidence_interval"] = {
                "lower": ci_lower * future_days,
                "upper": ci_upper * future_days,
                "probability_range": (ci_lower, ci_upper)
            }
        
        return predictions

# ========================= STREAMLIT APP =========================

def initialize_session_state():
    """Initialize session state variables"""
    if 'users' not in st.session_state:
        st.session_state.users = {}
    if 'current_user' not in st.session_state:
        st.session_state.current_user = None
    if 'page' not in st.session_state:
        st.session_state.page = 'login'

def create_habit_form():
    """Create new habit form"""
    st.subheader("🎯 Create New Habit")
    
    with st.form("new_habit_form"):
        col1, col2 = st.columns(2)
        
        with col1:
            habit_name = st.text_input("Habit Name", placeholder="e.g., Drink 8 glasses of water")
            
            # Category selection
            categories = list(HabitCategory)
            category_options = [f"{cat.icon} {cat.label}" for cat in categories]
            selected_category_idx = st.selectbox("Category", range(len(category_options)), 
                                                format_func=lambda x: category_options[x])
            selected_category = categories[selected_category_idx]
        
        with col2:
            # Difficulty selection
            difficulties = list(HabitDifficulty)
            difficulty_options = [f"{diff.icon} {diff.label} ({diff.points} pts)" for diff in difficulties]
            selected_difficulty_idx = st.selectbox("Difficulty", range(len(difficulty_options)), 
                                                   format_func=lambda x: difficulty_options[x], index=1)
            selected_difficulty = difficulties[selected_difficulty_idx]
            
            # Habit type
            habit_type = st.selectbox("Frequency", ["Daily", "Weekly"])
        
        # Additional options for weekly habits
        target_days = 1
        if habit_type == "Weekly":
            target_days = st.slider("Days per week", 1, 7, 1)
        
        submitted = st.form_submit_button("Create Habit", type="primary")
        
        if submitted and habit_name:
            user = st.session_state.current_user
            
            # Check if habit already exists
            if user.get_habit(habit_name):
                st.error(f"Habit '{habit_name}' already exists!")
            else:
                # Create habit based on type
                if habit_type == "Daily":
                    habit = DailyHabit(habit_name, selected_category, selected_difficulty)
                else:
                    habit = WeeklyHabit(habit_name, selected_category, selected_difficulty, target_days)
                
                user.add_habit(habit)
                st.success(f"✅ Habit '{habit_name}' created successfully!")
                st.rerun()

def display_habits_overview():
    """Display habits overview"""
    user = st.session_state.current_user
    
    if not user.habits:
        st.info("📝 No habits yet. Create your first habit to get started!")
        return
    
    # Summary metrics
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Total Habits", len(user.habits))
    
    with col2:
        st.metric("Level", user.level)
    
    with col3:
        st.metric("Total Points", user.total_points)
    
    with col4:
        completable_today = len([h for h in user.habits if h.can_complete_today()])
        st.metric("Available Today", completable_today)
    
    # Habits list
    st.subheader("📋 Your Habits")
    
    for habit in user.habits:
        with st.container():
            col1, col2, col3, col4, col5 = st.columns([3, 1, 1, 1, 1])
            
            with col1:
                completable = "✅" if habit.can_complete_today() else "⏳"
                st.write(f"{completable} {habit.category.icon} **{habit.name}**")
                st.caption(f"{habit.difficulty.icon} {habit.difficulty.label}")
            
            with col2:
                streak = habit.get_current_streak()
                st.metric("Streak", f"{streak} days")
            
            with col3:
                rate = habit.get_completion_rate()
                st.metric("Rate", f"{rate:.1f}%")
            
            with col4:
                st.metric("Points", habit.total_points)
            
            with col5:
                if habit.can_complete_today():
                    if st.button("Complete", key=f"complete_{habit.name}"):
                        success, message, points = habit.mark_complete()
                        if success:
                            st.success(message)
                            # Check for new achievements
                            new_achievements = user.check_achievements()
                            if new_achievements:
                                st.balloons()
                                st.success(f"🏅 New achievements: {', '.join(new_achievements)}")
                            st.rerun()
                        else:
                            st.error(message)
                else:
                    st.write("✓ Done")
            
            st.divider()

def complete_habits_page():
    """Complete habits page"""
    user = st.session_state.current_user
    
    st.subheader("✅ Complete Habits")
    
    # Filter available habits
    available_habits = [h for h in user.habits if h.can_complete_today()]
    
    if not available_habits:
        st.success("🎉 All available habits completed for today!")
        st.balloons()
        return
    
    st.info(f"📝 {len(available_habits)} habit(s) available to complete today")
    
    # Create completion form
    for habit in available_habits:
        with st.expander(f"{habit.category.icon} {habit.name}", expanded=True):
            col1, col2 = st.columns([2, 1])
            
            with col1:
                st.write(f"**Difficulty:** {habit.difficulty.icon} {habit.difficulty.label}")
                st.write(f"**Points:** {habit.difficulty.points}")
                st.write(f"**Current Streak:** {habit.get_current_streak()} days")
                
                notes = st.text_area("Notes (optional)", key=f"notes_{habit.name}", height=60)
            
            with col2:
                if st.button("Mark Complete", key=f"mark_complete_{habit.name}", type="primary"):
                    success, message, points = habit.mark_complete(notes)
                    if success:
                        st.success(message)
                        # Check for new achievements
                        new_achievements = user.check_achievements()
                        if new_achievements:
                            st.balloons()
                            st.success(f"🏅 New achievements: {', '.join(new_achievements)}")
                        st.rerun()
                    else:
                        st.error(message)

def analytics_page():
    """Analytics and charts page"""
    user = st.session_state.current_user
    
    if not user.habits:
        st.info("📝 No habits to analyze. Create some habits first!")
        return
    
    st.subheader("📊 Analytics Dashboard")
    
    # Statistics overview
    stats = user.get_statistics()
    
    if "message" in stats:
        st.info(stats["message"])
        return
    
    # Key metrics
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("Average Completion Rate", f"{stats['avg_completion_rate']}%")
    
    with col2:
        st.metric("Best Streak", f"{stats['max_streak']} days")
    
    with col3:
        st.metric("Average Streak", f"{stats['avg_streak']:.1f} days")
    
    # Category breakdown chart
    if stats['category_breakdown']:
        st.subheader("📂 Points by Category")
        
        categories = list(stats['category_breakdown'].keys())
        points = list(stats['category_breakdown'].values())
        
        fig = px.pie(values=points, names=categories, title="Points Distribution by Category")
        st.plotly_chart(fig, use_container_width=True)
    
    # Completion rate comparison
    st.subheader("📈 Habit Performance Comparison")
    
    habit_names = [habit.name for habit in user.habits]
    completion_rates = [habit.get_completion_rate() for habit in user.habits]
    streaks = [habit.get_current_streak() for habit in user.habits]
    
    df = pd.DataFrame({
        'Habit': habit_names,
        'Completion Rate (%)': completion_rates,
        'Current Streak (days)': streaks
    })
    
    fig = px.bar(df, x='Habit', y='Completion Rate (%)', 
                 title='Completion Rates by Habit',
                 color='Completion Rate (%)',
                 color_continuous_scale='viridis')
    fig.update_xaxes(tickangle=45)
    st.plotly_chart(fig, use_container_width=True)
    
    # Streak comparison
    fig2 = px.bar(df, x='Habit', y='Current Streak (days)', 
                  title='Current Streaks by Habit',
                  color='Current Streak (days)',
                  color_continuous_scale='plasma')
    fig2.update_xaxes(tickangle=45)
    st.plotly_chart(fig2, use_container_width=True)
    
    # Progress heatmap for selected habit
    st.subheader("🔥 Progress Heatmap")
    selected_habit_name = st.selectbox("Select habit for detailed view", habit_names)
    
    if selected_habit_name:
        selected_habit = user.get_habit(selected_habit_name)
        
        # Create heatmap data (last 90 days)
        end_date = datetime.now().date()
        start_date = end_date - timedelta(days=89)
        
        # Get completion dates
        completion_dates = set()
        for record in selected_habit._completion_history:
            record_date = datetime.strptime(record.date, "%Y-%m-%d").date()
            if start_date <= record_date <= end_date:
                completion_dates.add(record_date)
        
        # Create calendar-like data
        dates = []
        values = []
        
        current_date = start_date
        while current_date <= end_date:
            dates.append(current_date.strftime("%Y-%m-%d"))
            values.append(1 if current_date in completion_dates else 0)
            current_date += timedelta(days=1)
        
        # Create heatmap
        df_heatmap = pd.DataFrame({
            'Date': dates,
            'Completed': values
        })
        
        # Group by week
        df_heatmap['Date'] = pd.to_datetime(df_heatmap['Date'])
        df_heatmap['Week'] = df_heatmap['Date'].dt.isocalendar().week
        df_heatmap['Day'] = df_heatmap['Date'].dt.day_name()
        
        # Create pivot table for heatmap
        heatmap_data = df_heatmap.pivot_table(values='Completed', index='Week', columns='Day', aggfunc='sum', fill_value=0)
        
        # Reorder columns to start with Monday
        day_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
        heatmap_data = heatmap_data.reindex(columns=day_order, fill_value=0)
        
        fig3 = px.imshow(heatmap_data, 
                        title=f"90-Day Progress for {selected_habit_name}",
                        color_continuous_scale=['lightgray', 'green'],
                        labels={'x': 'Day of Week', 'y': 'Week', 'color': 'Completed'})
        st.plotly_chart(fig3, use_container_width=True)

def goals_page():
    """Goals management page"""
    user = st.session_state.current_user
    
    st.subheader("🎯 Goals Management")
    
    if not user.habits:
        st.info("📝 Create some habits first to set goals!")
        return
    
    # Display existing goals
    habits_with_goals = [h for h in user.habits if h.goal]
    
    if habits_with_goals:
        st.write("### Current Goals")
        
        for habit in habits_with_goals:
            progress = habit.get_goal_progress()
            
            with st.expander(f"{habit.category.icon} {habit.name}", expanded=True):
                col1, col2 = st.columns(2)
                
                with col1:
                    current_streak = habit.get_current_streak()
                    total_completions = len(habit._completion_history)
                    
                    st.write(f"**Streak Goal:** {current_streak}/{habit.goal.target_streak} days")
                    st.progress(progress['streak_progress'] / 100)
                    
                    st.write(f"**Completion Goal:** {total_completions}/{habit.goal.target_completions}")
                    st.progress(progress['completion_progress'] / 100)
                
                with col2:
                    if habit.goal.deadline:
                        days_left = (habit.goal.deadline - datetime.now()).days
                        st.write(f"**Deadline:** {habit.goal.deadline.strftime('%Y-%m-%d')}")
                        st.write(f"**Days Left:** {days_left}")
                    
                    if habit.goal.reward:
                        st.write(f"**Reward:** {habit.goal.reward}")
                    
                    if progress['streak_achieved'] and progress['completions_achieved']:
                        st.success("🎉 GOAL ACHIEVED!")
                        st.balloons()
    
    # Set new goal
    st.write("### Set New Goal")
    
    habits_without_goals = [h for h in user.habits if not h.goal]
    
    if not habits_without_goals:
        st.info("All habits already have goals!")
    else:
        with st.form("set_goal_form"):
            selected_habit_name = st.selectbox("Select Habit", 
                                             [h.name for h in habits_without_goals])
            
            col1, col2 = st.columns(2)
            
            with col1:
                target_streak = st.number_input("Target Streak (days)", min_value=1, value=30)
                target_completions = st.number_input("Target Completions", min_value=1, value=50)
            
            with col2:
                deadline = st.date_input("Deadline (optional)", value=None)
                reward = st.text_input("Reward Description (optional)")
            
            if st.form_submit_button("Set Goal"):
                selected_habit = user.get_habit(selected_habit_name)
                deadline_dt = datetime.combine(deadline, datetime.min.time()) if deadline else None
                
                selected_habit.set_goal(target_streak, target_completions, deadline_dt, reward or None)
                st.success(f"✅ Goal set for {selected_habit_name}!")
                st.rerun()

def profile_page():
    """User profile and statistics page"""
    user = st.session_state.current_user
    
    st.subheader(f"👤 Profile - {user._full_name}")
    
    # Profile overview
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.info(f"**Username:** {user.username}")
        st.info(f"**Level:** {user.level}")
    
    with col2:
        st.info(f"**Total Points:** {user.total_points}")
        st.info(f"**Habits:** {len(user.habits)}")
    
    with col3:
        creation_date = user._creation_date.strftime("%Y-%m-%d")
        st.info(f"**Member Since:** {creation_date}")
        days_active = (datetime.now() - user._creation_date).days
        st.info(f"**Days Active:** {days_active}")
    
    # Achievements
    if user._achievements:
        st.subheader("🏅 Achievements")
        
        achievement_cols = st.columns(3)
        for i, achievement in enumerate(user._achievements):
            with achievement_cols[i % 3]:
                st.success(f"🏆 {achievement}")
    else:
        st.info("No achievements yet. Keep building habits to unlock achievements!")
    
    # Statistics
    stats = user.get_statistics()
    
    if "message" not in stats:
        st.subheader("📊 Detailed Statistics")
        
        # Create DataFrame for habits overview
        habits_data = []
        for habit in user.habits:
            habits_data.append({
                'Habit': habit.name,
                'Category': habit.category.label,
                'Difficulty': habit.difficulty.label,
                'Streak': habit.get_current_streak(),
                'Completion Rate': f"{habit.get_completion_rate():.1f}%",
                'Total Points': habit.total_points
            })
        
        df = pd.DataFrame(habits_data)
        st.dataframe(df, use_container_width=True)
        
        # Recent activity
        if stats['recent_activity']:
            st.subheader("🔥 Recent Activity")
            
            activity_data = []
            for date, habit_name, points in stats['recent_activity']:
                activity_data.append({
                    'Date': date,
                    'Habit': habit_name,
                    'Points': points
                })
            
            df_activity = pd.DataFrame(activity_data)
            st.dataframe(df_activity, use_container_width=True)

def settings_page():
    """Settings and preferences page"""
    user = st.session_state.current_user
    
    st.subheader("⚙️ Settings")
    
    # Profile settings
    st.write("### Profile Information")
    
    with st.form("profile_form"):
        full_name = st.text_input("Full Name", value=user._full_name)
        email = st.text_input("Email", value=user._email)
        
        if st.form_submit_button("Update Profile"):
            user._full_name = full_name
            user._email = email
            st.success("✅ Profile updated!")
    
    # Preferences
    st.write("### Preferences")
    
    with st.form("preferences_form"):
        notification_time = st.time_input("Preferred Notification Time", 
                                        value=datetime.strptime(user._preferences['notification_time'], '%H:%M').time())
        weekly_goal = st.number_input("Weekly Points Goal", 
                                    min_value=1, 
                                    value=user._preferences['weekly_goal'])
        
        if st.form_submit_button("Update Preferences"):
            user._preferences['notification_time'] = notification_time.strftime('%H:%M')
            user._preferences['weekly_goal'] = weekly_goal
            st.success("✅ Preferences updated!")
    
    # Data management
    st.write("### Data Management")
    
    col1, col2 = st.columns(2)
    
    with col1:
        if st.button("📤 Export Data"):
            export_data = {
                'export_date': datetime.now().isoformat(),
                'user_data': {
                    'username': user.username,
                    'full_name': user._full_name,
                    'email': user._email,
                    'total_points': user.total_points,
                    'level': user.level,
                    'achievements': user._achievements,
                    'habits_count': len(user.habits)
                }
            }
            
            st.download_button(
                label="Download Export",
                data=json.dumps(export_data, indent=2),
                file_name=f"{user.username}_export_{datetime.now().strftime('%Y%m%d')}.json",
                mime="application/json"
            )
    
    with col2:
        if st.button("🗑️ Reset All Data", type="secondary"):
            st.warning("This action cannot be undone!")
            confirm = st.checkbox("I understand this will delete all my habits and progress")
            if confirm and st.button("Confirm Reset", type="primary"):
                user._habits = []
                user._achievements = []
                st.success("✅ All data reset!")
                st.rerun()

def mathematical_analytics_page():
    """Mathematical analytics page with Linear Algebra concepts"""
    user = st.session_state.current_user
    
    if not user.habits:
        st.info("📝 Create some habits first to see mathematical analysis!")
        return
    
    st.subheader("🔢 Mathematical Analytics")
    st.markdown("*Linear Algebra & Vector Analysis Applied to Habit Tracking*")
    
    tab1, tab2, tab3, tab4 = st.tabs(["📊 Habit Matrix", "🔗 Correlations", "📐 Vector Analysis", "🎯 PCA"])
    
    with tab1:
        st.write("### Habit Completion Matrix")
        st.markdown("Matrix representation of your habit completions over time (rows = habits, columns = days)")
        
        days = st.slider("Analysis period (days)", 7, 90, 30)
        
        habit_matrix = LinearAlgebraAnalytics.create_habit_matrix(user, days)
        
        if habit_matrix.size > 0:
            # Create DataFrame for visualization
            end_date = datetime.now().date()
            date_range = [(end_date - timedelta(days=i)).strftime("%m-%d") for i in range(days-1, -1, -1)]
            habit_names = [habit.name for habit in user.habits]
            
            df_matrix = pd.DataFrame(habit_matrix, index=habit_names, columns=date_range)
            
            # Display matrix as heatmap
            fig = px.imshow(df_matrix, 
                           title=f"Habit Completion Matrix (Last {days} days)",
                           color_continuous_scale=['lightgray', 'green'],
                           aspect='auto')
            fig.update_layout(height=max(300, len(user.habits) * 40))
            st.plotly_chart(fig, use_container_width=True)
            
            # Matrix properties
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Matrix Dimensions", f"{habit_matrix.shape[0]} × {habit_matrix.shape[1]}")
            with col2:
                completion_rate = np.mean(habit_matrix) * 100
                st.metric("Overall Completion Rate", f"{completion_rate:.1f}%")
            with col3:
                matrix_density = np.count_nonzero(habit_matrix) / habit_matrix.size * 100
                st.metric("Matrix Density", f"{matrix_density:.1f}%")
    
    with tab2:
        st.write("### Habit Correlation Analysis")
        st.markdown("Statistical correlation between different habits using Pearson correlation coefficient")
        
        if len(user.habits) < 2:
            st.info("Need at least 2 habits for correlation analysis")
        else:
            corr_matrix = LinearAlgebraAnalytics.habit_correlation_matrix(user, days)
            
            if corr_matrix.size > 0:
                habit_names = [habit.name for habit in user.habits]
                df_corr = pd.DataFrame(corr_matrix, index=habit_names, columns=habit_names)
                
                # Correlation heatmap
                fig = px.imshow(df_corr, 
                               title="Habit Correlation Matrix",
                               color_continuous_scale='RdBu',
                               zmin=-1, zmax=1)
                fig.update_layout(height=max(400, len(user.habits) * 50))
                st.plotly_chart(fig, use_container_width=True)
                
                # Interpretation
                st.write("**🔍 Correlation Interpretation:**")
                st.write("- **+1.0**: Perfect positive correlation (habits always done together)")
                st.write("- **0.0**: No correlation (habits are independent)")
                st.write("- **-1.0**: Perfect negative correlation (habits never done together)")
                
                # Find strongest correlations
                if len(habit_names) > 1:
                    # Get upper triangle correlations (excluding diagonal)
                    mask = np.triu(np.ones_like(corr_matrix, dtype=bool), k=1)
                    corr_values = corr_matrix[mask]
                    
                    if len(corr_values) > 0:
                        max_corr_idx = np.unravel_index(np.argmax(np.abs(corr_values)), corr_matrix.shape)
                        max_corr_idx = np.where(mask)[0][np.argmax(np.abs(corr_values))], np.where(mask)[1][np.argmax(np.abs(corr_values))]
                        max_corr = corr_matrix[max_corr_idx]
                        
                        st.write(f"**🔗 Strongest Correlation:** {habit_names[max_corr_idx[0]]} ↔ {habit_names[max_corr_idx[1]]} ({max_corr:.3f})")
    
    with tab3:
        st.write("### Vector Space Analysis")
        st.markdown("Representing habits as vectors in multi-dimensional space")
        
        vector_analysis = LinearAlgebraAnalytics.habit_vector_analysis(user)
        
        if "error" not in vector_analysis:
            # Display vector information
            st.write("**📊 Habit Feature Vectors:**")
            vectors_df = pd.DataFrame(
                vector_analysis["vectors"],
                columns=vector_analysis["feature_dimensions"],
                index=vector_analysis["habit_names"]
            )
            st.dataframe(vectors_df)
            
            # Vector magnitudes
            st.write("**📏 Vector Magnitudes (Overall Habit Strength):**")
            magnitude_df = pd.DataFrame({
                'Habit': vector_analysis["habit_names"],
                'Magnitude': vector_analysis["magnitudes"]
            })
            
            fig = px.bar(magnitude_df, x='Habit', y='Magnitude',
                        title='Habit Vector Magnitudes',
                        color='Magnitude',
                        color_continuous_scale='viridis')
            st.plotly_chart(fig, use_container_width=True)
            
            # Angles between vectors
            if vector_analysis["angles"]:
                st.write("**📐 Angles Between Habit Vectors (degrees):**")
                angles_df = pd.DataFrame([
                    {'Habit Pair': pair, 'Angle (degrees)': angle}
                    for pair, angle in vector_analysis["angles"].items()
                ])
                st.dataframe(angles_df)
                
                st.info("💡 **Interpretation:** Smaller angles indicate more similar habit patterns")
    
    with tab4:
        st.write("### Principal Component Analysis (PCA)")
        st.markdown("Dimensionality reduction to find the main patterns in your habit data")
        
        if len(user.habits) < 2:
            st.info("Need at least 2 habits for PCA analysis")
        else:
            pca_result = LinearAlgebraAnalytics.principal_component_analysis(user, days)
            
            if "error" not in pca_result:
                # Explained variance
                st.write("**📊 Explained Variance by Component:**")
                variance_df = pd.DataFrame({
                    'Component': [f'PC{i+1}' for i in range(len(pca_result["explained_variance_ratio"]))],
                    'Explained Variance': pca_result["explained_variance_ratio"],
                    'Cumulative Variance': pca_result["cumulative_variance"]
                })
                
                fig = px.bar(variance_df, x='Component', y='Explained Variance',
                            title='PCA Explained Variance Ratio')
                st.plotly_chart(fig, use_container_width=True)
                
                # Cumulative variance
                fig2 = px.line(variance_df, x='Component', y='Cumulative Variance',
                              title='Cumulative Explained Variance',
                              markers=True)
                fig2.add_hline(y=0.8, line_dash="dash", line_color="red",
                              annotation_text="80% Variance Threshold")
                st.plotly_chart(fig2, use_container_width=True)
                
                # Interpretation
                n_components_80 = np.argmax(pca_result["cumulative_variance"] >= 0.8) + 1
                st.write(f"**🎯 Key Insight:** {n_components_80} component(s) explain 80% of the variance in your habit patterns")
            else:
                st.info(pca_result["error"])

def statistical_analysis_page():
    """Statistical analysis page with Probability & Statistics concepts"""
    user = st.session_state.current_user
    
    if not user.habits:
        st.info("📝 Create some habits first to see statistical analysis!")
        return
    
    st.subheader("📈 Statistical Analysis")
    st.markdown("*Probability Theory & Statistics Applied to Habit Success*")
    
    tab1, tab2, tab3, tab4 = st.tabs(["🎲 Probability", "📊 Distributions", "🔬 Hypothesis Testing", "🎰 Monte Carlo"])
    
    with tab1:
        st.write("### Habit Success Probability Analysis")
        
        selected_habit = st.selectbox("Select habit for analysis", 
                                     [h.name for h in user.habits],
                                     key="prob_habit")
        
        if selected_habit:
            habit = user.get_habit(selected_habit)
            analysis = StatisticalAnalytics.completion_probability_analysis(habit)
            
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.metric("Success Probability", f"{analysis['probability_success']:.3f}")
                st.metric("Failure Probability", f"{analysis['probability_failure']:.3f}")
            
            with col2:
                st.metric("Expected Completions (30 days)", f"{analysis['expected_completions_30_days']:.1f}")
                st.metric("Standard Deviation", f"{analysis['standard_deviation']:.2f}")
            
            with col3:
                ci_lower, ci_upper = analysis['confidence_interval_95']
                st.metric("95% Confidence Interval", f"[{ci_lower:.3f}, {ci_upper:.3f}]")
            
            # Binomial distribution visualization
            st.write("**📊 Binomial Distribution (30-day predictions):**")
            n_trials = 30
            p = analysis['probability_success']
            
            x_values = np.arange(0, n_trials + 1)
            probabilities = [stats.binom.pmf(k, n_trials, p) for k in x_values]
            
            fig = px.bar(x=x_values, y=probabilities,
                        title=f'Probability Distribution of Completions in 30 Days',
                        labels={'x': 'Number of Completions', 'y': 'Probability'})
            
            # Add expected value line
            expected = analysis['expected_completions_30_days']
            fig.add_vline(x=expected, line_dash="dash", line_color="red",
                         annotation_text=f"Expected: {expected:.1f}")
            
            st.plotly_chart(fig, use_container_width=True)
    
    with tab2:
        st.write("### Streak Distribution Analysis")
        
        selected_habit = st.selectbox("Select habit for streak analysis", 
                                     [h.name for h in user.habits],
                                     key="streak_habit")
        
        if selected_habit:
            habit = user.get_habit(selected_habit)
            streak_analysis = StatisticalAnalytics.streak_distribution_analysis(habit)
            
            if "error" not in streak_analysis:
                # Descriptive statistics
                stats_data = streak_analysis["descriptive_stats"]
                
                col1, col2, col3, col4 = st.columns(4)
                with col1:
                    st.metric("Mean Streak", f"{stats_data['mean']:.1f} days")
                with col2:
                    st.metric("Median Streak", f"{stats_data['median']:.1f} days")
                with col3:
                    st.metric("Max Streak", f"{stats_data['max']} days")
                with col4:
                    st.metric("Std Deviation", f"{stats_data['std']:.2f}")
                
                # Streak histogram
                streaks = streak_analysis["all_streaks"]
                if streaks:
                    fig = px.histogram(x=streaks, nbins=min(20, len(set(streaks))),
                                     title="Historical Streak Length Distribution",
                                     labels={'x': 'Streak Length (days)', 'y': 'Frequency'})
                    st.plotly_chart(fig, use_container_width=True)
                
                # Probability predictions
                if streak_analysis["streak_probabilities"]:
                    st.write("**🎯 Streak Achievement Probabilities:**")
                    prob_data = []
                    for target, prob in streak_analysis["streak_probabilities"].items():
                        days = target.replace("_days", "")
                        prob_data.append({'Target Streak': f"{days} days", 'Probability': f"{prob:.4f}", 'Percentage': f"{prob*100:.2f}%"})
                    
                    st.dataframe(pd.DataFrame(prob_data), use_container_width=True)
            else:
                st.info(streak_analysis["error"])
    
    with tab3:
        st.write("### Hypothesis Testing")
        st.markdown("Compare completion rates between two habits using statistical tests")
        
        if len(user.habits) < 2:
            st.info("Need at least 2 habits for hypothesis testing")
        else:
            col1, col2 = st.columns(2)
            
            with col1:
                habit1 = st.selectbox("First habit", [h.name for h in user.habits], key="hyp_habit1")
            with col2:
                habit2 = st.selectbox("Second habit", [h.name for h in user.habits], key="hyp_habit2")
            
            if habit1 != habit2:
                test_result = StatisticalAnalytics.hypothesis_testing(user, habit1, habit2)
                
                if "error" not in test_result:
                    # Test results
                    st.write("**🔬 Statistical Test Results:**")
                    
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        st.metric("Test Statistic (z)", f"{test_result['test_statistic']:.4f}")
                    with col2:
                        st.metric("P-value", f"{test_result['p_value']:.6f}")
                    with col3:
                        significance = "Yes" if test_result['significant'] else "No"
                        st.metric("Significant (α=0.05)", significance)
                    
                    # Interpretation
                    st.write("**📋 Hypothesis:**")
                    st.write(f"- **H₀:** {test_result['hypothesis']}")
                    st.write(f"- **H₁:** {test_result['alternative']}")
                    
                    # Results
                    if test_result['significant']:
                        st.success(f"**Result:** {test_result['interpretation']} (p < 0.05)")
                        st.write("We reject the null hypothesis. There is significant evidence that the habits have different completion rates.")
                    else:
                        st.info(f"**Result:** {test_result['interpretation']} (p ≥ 0.05)")
                        st.write("We fail to reject the null hypothesis. There is insufficient evidence that the habits have different completion rates.")
                    
                    # Effect size
                    effect_size = abs(test_result['effect_size_h'])
                    if effect_size < 0.2:
                        effect_desc = "Small"
                    elif effect_size < 0.5:
                        effect_desc = "Medium"
                    else:
                        effect_desc = "Large"
                    
                    st.write(f"**Effect Size (Cohen's h):** {effect_size:.3f} ({effect_desc} effect)")
                else:
                    st.error(test_result["error"])
    
    with tab4:
        st.write("### Monte Carlo Simulation")
        st.markdown("Predict future streak potential using random simulation")
        
        selected_habit = st.selectbox("Select habit for simulation", 
                                     [h.name for h in user.habits],
                                     key="mc_habit")
        
        col1, col2 = st.columns(2)
        with col1:
            sim_days = st.slider("Simulation period (days)", 30, 365, 180)
        with col2:
            num_sims = st.slider("Number of simulations", 100, 5000, 1000)
        
        if selected_habit and st.button("Run Simulation", type="primary"):
            habit = user.get_habit(selected_habit)
            
            with st.spinner("Running Monte Carlo simulation..."):
                mc_result = StatisticalAnalytics.monte_carlo_streak_simulation(habit, sim_days, num_sims)
            
            if "error" not in mc_result:
                # Simulation results
                streak_stats = mc_result["max_streak_stats"]
                
                col1, col2, col3, col4 = st.columns(4)
                with col1:
                    st.metric("Mean Max Streak", f"{streak_stats['mean']:.1f} days")
                with col2:
                    st.metric("Median Max Streak", f"{streak_stats['median']:.1f} days")
                with col3:
                    st.metric("90th Percentile", f"{streak_stats['percentiles']['90th']:.0f} days")
                with col4:
                    st.metric("Best Case Scenario", f"{streak_stats['max']:.0f} days")
                
                # Probability insights
                st.write("**🎯 Streak Achievement Probabilities:**")
                probs = mc_result["probabilities"]
                prob_df = pd.DataFrame([
                    {"Streak Target": "7+ days", "Probability": f"{probs['streak_7_plus']:.1%}"},
                    {"Streak Target": "30+ days", "Probability": f"{probs['streak_30_plus']:.1%}"},
                    {"Streak Target": "100+ days", "Probability": f"{probs['streak_100_plus']:.1%}"}
                ])
                st.dataframe(prob_df, use_container_width=True)
                
                # Distribution visualization
                st.write("**📊 Simulated Max Streak Distribution:**")
                # Note: In a real implementation, you'd store the individual simulation results
                # For now, we'll create a theoretical distribution based on the statistics
                x = np.linspace(0, streak_stats['max'], 100)
                y = stats.norm.pdf(x, streak_stats['mean'], streak_stats['std'])
                
                fig = go.Figure()
                fig.add_trace(go.Scatter(x=x, y=y, mode='lines', name='Probability Density'))
                fig.add_vline(x=streak_stats['mean'], line_dash="dash", line_color="red",
                             annotation_text=f"Mean: {streak_stats['mean']:.1f}")
                fig.update_layout(title="Predicted Max Streak Distribution",
                                 xaxis_title="Max Streak Length (days)",
                                 yaxis_title="Probability Density")
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.error(mc_result["error"])

def predictive_modeling_page():
    """Predictive modeling page"""
    user = st.session_state.current_user
    
    if not user.habits:
        st.info("📝 Create some habits first to see predictive models!")
        return
    
    st.subheader("🔮 Predictive Modeling")
    st.markdown("*Machine Learning & Predictive Analytics for Habit Success*")
    
    selected_habit = st.selectbox("Select habit for prediction", 
                                 [h.name for h in user.habits])
    
    future_days = st.slider("Prediction horizon (days)", 7, 90, 30)
    
    if selected_habit:
        habit = user.get_habit(selected_habit)
        predictions = PredictiveModeling.predict_habit_success(habit, future_days)
        
        if "error" not in predictions:
            st.write("### 📊 Prediction Models Comparison")
            
            # Model comparison
            models_df = pd.DataFrame([
                {
                    "Model": "Basic Probability",
                    "Success Rate": f"{predictions['basic_model']['probability']:.1%}",
                    "Expected Completions": f"{predictions['basic_model']['expected_completions']:.1f}",
                    "Description": "Based on historical completion rate"
                },
                {
                    "Model": "Streak-Adjusted",
                    "Success Rate": f"{predictions['streak_adjusted_model']['probability']:.1%}",
                    "Expected Completions": f"{predictions['streak_adjusted_model']['expected_completions']:.1f}",
                    "Description": "Accounts for current momentum/streak"
                },
                {
                    "Model": "Trend-Adjusted",
                    "Success Rate": f"{predictions['trend_adjusted_model']['probability']:.1%}",
                    "Expected Completions": f"{predictions['trend_adjusted_model']['expected_completions']:.1f}",
                    "Description": "Considers recent performance trends"
                }
            ])
            
            st.dataframe(models_df, use_container_width=True)
            
            # Visualization
            models = ['Basic', 'Streak-Adjusted', 'Trend-Adjusted']
            expected_values = [
                predictions['basic_model']['expected_completions'],
                predictions['streak_adjusted_model']['expected_completions'],
                predictions['trend_adjusted_model']['expected_completions']
            ]
            
            fig = px.bar(x=models, y=expected_values,
                        title=f"Predicted Completions - Next {future_days} Days",
                        labels={'x': 'Prediction Model', 'y': 'Expected Completions'},
                        color=expected_values,
                        color_continuous_scale='viridis')
            st.plotly_chart(fig, use_container_width=True)
            
            # Confidence intervals
            if "confidence_interval" in predictions:
                ci = predictions["confidence_interval"]
                st.write("### 📏 Prediction Confidence Interval")
                
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Lower Bound (95%)", f"{ci['lower']:.1f} completions")
                with col2:
                    st.metric("Upper Bound (95%)", f"{ci['upper']:.1f} completions")
                with col3:
                    range_size = ci['upper'] - ci['lower']
                    st.metric("Prediction Range", f"±{range_size/2:.1f} completions")
                
                st.info("💡 **Interpretation:** We can be 95% confident that your actual completions will fall within this range.")
            
            # Recommendations
            st.write("### 💡 AI Recommendations")
            
            current_rate = predictions['basic_model']['probability']
            streak_boost = predictions['streak_adjusted_model']['probability'] - current_rate
            
            if current_rate < 0.5:
                st.warning("🎯 **Focus Area:** Your completion rate is below 50%. Consider:")
                st.write("- Reducing habit difficulty or frequency")
                st.write("- Setting up environmental cues")
                st.write("- Using habit stacking techniques")
            elif current_rate < 0.8:
                st.info("📈 **Growth Opportunity:** You're doing well! To improve:")
                st.write("- Track your habit triggers and barriers")
                st.write("- Set mini-goals within your habit")
                st.write("- Celebrate small wins")
            else:
                st.success("🏆 **Excellent Performance:** You're crushing this habit!")
                st.write("- Consider increasing the challenge")
                st.write("- Help others by sharing your strategies")
                st.write("- Use this habit to anchor new ones")
            
            if streak_boost > 0.05:
                st.success(f"🔥 **Streak Power:** Your current streak is boosting success probability by {streak_boost:.1%}!")
        else:
            st.error(predictions["error"])

def main():
    """Main Streamlit application"""
    st.set_page_config(
        page_title="Advanced Habit Tracker",
        page_icon="🎯",
        layout="wide",
        initial_sidebar_state="expanded"
    )
    
    initialize_session_state()
    
    # Header
    st.title("🎯 Advanced Habit Tracker")
    st.markdown("*Professional Edition - Build Better Habits, Track Your Progress*")
    st.markdown("🔢 **NEW:** Mathematical Analytics with Linear Algebra & Statistics!")
    
    # Login/User Management
    if st.session_state.current_user is None:
        st.markdown("---")
        
        # User login/creation
        tab1, tab2 = st.tabs(["🔐 Login", "📝 Create Account"])
        
        with tab1:
            st.subheader("Login to Your Account")
            
            if st.session_state.users:
                username = st.selectbox("Select User", list(st.session_state.users.keys()))
                
                if st.button("Login", type="primary"):
                    st.session_state.current_user = st.session_state.users[username]
                    st.success(f"Welcome back, {st.session_state.current_user._full_name}!")
                    st.rerun()
            else:
                st.info("No users found. Create an account to get started!")
        
        with tab2:
            st.subheader("Create New Account")
            
            with st.form("create_account"):
                username = st.text_input("Username")
                full_name = st.text_input("Full Name")
                email = st.text_input("Email (optional)")
                
                if st.form_submit_button("Create Account"):
                    if username and username not in st.session_state.users:
                        user = UserProfile(username.lower(), email, full_name or username)
                        st.session_state.users[username.lower()] = user
                        st.session_state.current_user = user
                        st.success(f"Account created! Welcome, {user._full_name}!")
                        st.rerun()
                    elif username in st.session_state.users:
                        st.error("Username already exists!")
                    else:
                        st.error("Please enter a username!")
    
    else:
        # Main application
        user = st.session_state.current_user
        
        # Sidebar navigation
        with st.sidebar:
            st.write(f"👤 **{user._full_name}**")
            st.write(f"⭐ Level {user.level} | 💰 {user.total_points} pts")
            st.markdown("---")
            
            # Navigation
            pages = {
                "🏠 Dashboard": "dashboard",
                "➕ Add Habit": "add_habit", 
                "✅ Complete Habits": "complete",
                "📊 Analytics": "analytics",
                "🔢 Mathematical Analytics": "math_analytics",
                "📈 Statistical Analysis": "stats_analysis", 
                "🔮 Predictive Modeling": "predictive",
                "🎯 Goals": "goals",
                "👤 Profile": "profile",
                "⚙️ Settings": "settings"
            }
            
            selected_page = st.radio("Navigation", list(pages.keys()))
            current_page = pages[selected_page]
            
            st.markdown("---")
            
            # Quick stats
            if user.habits:
                available_today = len([h for h in user.habits if h.can_complete_today()])
                st.metric("Available Today", available_today)
                
                best_streak = max([h.get_current_streak() for h in user.habits])
                st.metric("Best Streak", f"{best_streak} days")
            
            st.markdown("---")
            
            # Logout
            if st.button("🚪 Logout"):
                st.session_state.current_user = None
                st.rerun()
        
        # Main content area
        if current_page == "dashboard":
            display_habits_overview()
        elif current_page == "add_habit":
            create_habit_form()
        elif current_page == "complete":
            complete_habits_page()
        elif current_page == "analytics":
            analytics_page()
        elif current_page == "math_analytics":
            mathematical_analytics_page()
        elif current_page == "stats_analysis":
            statistical_analysis_page()
        elif current_page == "predictive":
            predictive_modeling_page()
        elif current_page == "goals":
            goals_page()
        elif current_page == "profile":
            profile_page()
        elif current_page == "settings":
            settings_page()

if __name__ == "__main__":
    main()
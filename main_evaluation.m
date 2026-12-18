%% Estimation of portfolio h-step-ahead VaR and ES - Forecast Evaluation

% Change directory
cd 'C:/Users/Schick/Documents/Forschung/8_Portfolio_Var_ES_hstep'

close all
clc

% Directories
addpath('Data');
addpath(genpath('Code'));
addpath(genpath('Output'));

% Load return data
clear
ReturnData = readtable('CTC_RET.xlsx','VariableNamingRule','preserve');


%% MC Simulation results

% Number of replications
B = 1000;
clc

% GARCH-Normal and GARCH-t
BT_truepars_n = BackTestSimTable(B, 'dist', 'norm', 'EstPars', false);
BT_estpars_n  = BackTestSimTable(B, 'dist', 'norm', 'EstPars', true);
BT_truepars_t = BackTestSimTable(B, 'dist', 't', 'EstPars', false);
BT_estpars_t  = BackTestSimTable(B, 'dist', 't', 'EstPars', true);

% % Construct combined output for LaTeX (ready for copy and paste)
% TabTrue = BT_truepars_n.LaTeX;
% TabEst  = BT_estpars_n.LaTeX;
% TabEst.Properties.VariableNames = strcat(TabEst.Properties.VariableNames,'_2');
% disp([TabTrue([1,3],1:5) TabEst([1,3],2:5) TabTrue([1,3],6:end-1) TabEst([1,3],6:end); ...
%       TabTrue([2,4],1:5) TabEst([2,4],2:5) TabTrue([2,4],6:end-1) TabEst([2,4],6:end)])
% 
% TabTrue = BT_truepars_t.LaTeX;
% TabEst  = BT_estpars_t.LaTeX;
% TabEst.Properties.VariableNames = strcat(TabEst.Properties.VariableNames,'_2');
% disp([TabTrue([1,3],1:5) TabEst([1,3],2:5) TabTrue([1,3],6:end-1) TabEst([1,3],6:end); ...
%       TabTrue([2,4],1:5) TabEst([2,4],2:5) TabTrue([2,4],6:end-1) TabEst([2,4],6:end)])



%% Forecast evaluation for equally weighted portfolio (varying K and alpha)
clearvars -except ReturnData

% Numbe of assets K = 10, 30, or 50
K = 50;

% VaR and ES level
alpha = 0.01;
% alpha = 0.025;

% Re-estimation frequency
reest_freq = 21;

% Portfolio weights: 'equal' and 'GMV'
pfWeights = 'equal';

% Read in Returns 
VarNames = ReturnData.Properties.VariableNames;
VarNames = VarNames(2:K+1);
assets   = cellfun(@(x) x(2:end-1), VarNames, 'UniformOutput', false);
assets_q = strcat("'", assets, "'");
R        = table2array(ReturnData(:, assets_q));

% Read in VaR and ES forecasts per model
VaRandES = load_copula_models(K, reest_freq, pfWeights);

% Load univariate HEAVY and multivariate High Frequency models
VaRandES = merge_mv_models(VaRandES, pfWeights);

% Load copula HEAVY models
VaRandES = merge_copula_heavy_models(VaRandES);

% % Output for Anne
% VaRandES.VaR     = VaRandES.VaR(1001:end-9, :, :);
% VaRandES.ES      = VaRandES.ES(1001:end-9, :, :);
% VaRandES.EmpPITs = VaRandES.EmpPITs(1001:end-9, :);
% VaRandES.dates   = VaRandES.dates(1001:end-9);


%%% Out-of-sample evaluation of Baseline Models

% MCS significance level
SigLevel = 0.10;

% Dates excluded based on median loss differentials and main models
ModelEval = [12, 14, 16, 20, 32, 35, 33, 34, 26, 30, 27, 29]; 

EvalDates_sq = score_fz(VaRandES, R, 'HEval', 10, 'alpha_level', alpha, ...
    'Models_id', ModelEval, 'ExcludeQuant', 0.005, ...
    'DateStart', 20060201, 'DateEnd', 20231130, 'MCSTest', false, ...
    'Loss', 'QS');
EvalDates_fz = score_fz(VaRandES, R, 'HEval', 10, 'alpha_level', alpha, ...
    'Models_id', ModelEval, 'ExcludeQuant', 0.005, ...
    'DateStart', 20060201, 'DateEnd', 20231130, 'MCSTest', false, ...
    'Loss', 'FZ');


%%% Tick Loss (Quantile Score)
QS = score_fz(VaRandES, R, 'HEval', 10, 'alpha_level', alpha, ...
    'Models_id', ModelEval, 'PrintTable', false, 'DateStart', 20060201, ...
    'DateEnd', 20231130, 'ExcludeDates', [], ...
    'Decimals', 3, 'EvalDates', EvalDates_sq.dates_eval, ...
    'MCSLevel', SigLevel, 'Loss', 'QS');

%%% FZ Loss
FZ = score_fz(VaRandES, R, 'HEval', 10, 'alpha_level', alpha, ...
    'Models_id', ModelEval, 'PrintTable', false, 'DateStart', 20060201, ...
    'DateEnd', 20231130, 'ExcludeDates', [], ...
    'Decimals', 3, 'EvalDates', EvalDates_fz.dates_eval, ...
    'MCSLevel', SigLevel, 'Loss', 'FZ');

% Backtests
BT = VaRESBacktest(VaRandES, R, 'alpha_level', alpha, ...
    'Models_id', ModelEval, 'DateStart', 20060201, 'DateEnd', 20231130);

% Table for LaTeX
FZTab = FZ.LaTeX;
FZTab.Properties.VariableNames = strcat(FZTab.Properties.VariableNames,'_2');
disp([QS.LaTeX(:,1:3), FZTab(:,2:3), BT.LaTeX(:,2:end)])


%%% Out-of-sample evaluation of HEAVY models
ModelEval = [14, 16, 35, 33, 50, 49, 45, 43, 30, 27, 41, 38];

%%% Tick Loss (Quantile Score)
QS = score_fz(VaRandES, R, 'HEval', 10, 'alpha_level', alpha, ...
    'Models_id', ModelEval, 'PrintTable', false, 'DateStart', 20060201, ...
    'DateEnd', 20231130, 'ExcludeDates', [], ...
    'Decimals', 3, 'EvalDates', EvalDates_sq.dates_eval, ...
    'MCSLevel', SigLevel, 'Loss', 'QS');

%%% FZ Loss
FZ = score_fz(VaRandES, R, 'HEval', 10, 'alpha_level', alpha, ...
    'Models_id', ModelEval, 'PrintTable', false, 'DateStart', 20060201, ...
    'DateEnd', 20231130, 'ExcludeDates', [], ...
    'Decimals', 3, 'EvalDates', EvalDates_fz.dates_eval, ...
    'MCSLevel', SigLevel, 'Loss', 'FZ');

% Backtests
BT = VaRESBacktest(VaRandES, R, 'alpha_level', alpha, ...
    'Models_id', ModelEval, 'DateStart', 20060201, 'DateEnd', 20231130);

% Table for LaTeX
FZTab = FZ.LaTeX;
FZTab.Properties.VariableNames = strcat(FZTab.Properties.VariableNames,'_2');
disp([QS.LaTeX(:,1:3), FZTab(:,2:3), BT.LaTeX(:,2:end)])


%%% Out-of-sample evaluation of Skewness
ModelEval = [16, 18, 33, 36, 27, 28]; 

%%% Tick Loss (Quantile Score)
QS = score_fz(VaRandES, R, 'HEval', 10, 'alpha_level', alpha, ...
    'Models_id', ModelEval, 'PrintTable', false, 'DateStart', 20060201, ...
    'DateEnd', 20231130, 'ExcludeDates', [], ...
    'Decimals', 3, 'EvalDates', EvalDates_sq.dates_eval, ...
    'MCSLevel', SigLevel, 'Loss', 'QS');

%%% FZ Loss
FZ = score_fz(VaRandES, R, 'HEval', 10, 'alpha_level', alpha, ...
    'Models_id', ModelEval, 'PrintTable', false, 'DateStart', 20060201, ...
    'DateEnd', 20231130, 'ExcludeDates', [], ...
    'Decimals', 3, 'EvalDates', EvalDates_fz.dates_eval, ...
    'MCSLevel', SigLevel, 'Loss', 'FZ');

% Backtests
BT = VaRESBacktest(VaRandES, R, 'alpha_level', alpha, ...
    'Models_id', ModelEval, 'DateStart', 20060201, 'DateEnd', 20231130);

% Table for LaTeX
FZTab = FZ.LaTeX;
FZTab.Properties.VariableNames = strcat(FZTab.Properties.VariableNames,'_2');
disp([QS.LaTeX(:,1:3), FZTab(:,2:3), BT.LaTeX(:,2:end)])



%% Forecast evaluation for GMV portfolio (varying K and alpha)
clearvars -except ReturnData

% Numbe of assets K = 50
K = 50;

% VaR and ES level
alpha = 0.01;
alpha = 0.025;

% Re-estimation frequency
reest_freq = 21;

% Portfolio weights: 'equal' and 'GMV'
pfWeights = 'GMV';

% Read in Returns 
VarNames = ReturnData.Properties.VariableNames;
VarNames = VarNames(2:K+1);
assets   = cellfun(@(x) x(2:end-1), VarNames, 'UniformOutput', false);
assets_q = strcat("'", assets, "'");
R        = table2array(ReturnData(:, assets_q));

% Read in VaR and ES forecasts per model
VaRandES = load_copula_models(K, reest_freq, pfWeights);

% Load univariate HEAVY and multivariate High Frequency models
VaRandES = merge_mv_models(VaRandES, pfWeights);

% MCS significance level
SigLevel = 0.10;

% Dates excluded based on median loss differentials and main models
ModelEval = [2, 3, 4, 5, 11, 14, 12, 13, 6, 10, 7, 9]; 

EvalDates_sq = score_fz(VaRandES, R, 'HEval', 10, 'alpha_level', alpha, ...
    'Models_id', ModelEval, 'ExcludeQuant', 0.005, ...
    'DateStart', 20060201, 'DateEnd', 20231130, 'MCSTest', false, ...
    'Loss', 'QS');
EvalDates_fz = score_fz(VaRandES, R, 'HEval', 10, 'alpha_level', alpha, ...
    'Models_id', ModelEval, 'ExcludeQuant', 0.005, ...
    'DateStart', 20060201, 'DateEnd', 20231130, 'MCSTest', false, ...
    'Loss', 'FZ');


%%% Tick Loss (Quantile Score)
QS = score_fz(VaRandES, R, 'HEval', 10, 'alpha_level', alpha, ...
    'Models_id', ModelEval, 'PrintTable', false, 'DateStart', 20060201, ...
    'DateEnd', 20231130, 'ExcludeDates', [], ...
    'Decimals', 3, 'EvalDates', EvalDates_sq.dates_eval, ...
    'MCSLevel', SigLevel, 'Loss', 'QS');

%%% FZ Loss
FZ = score_fz(VaRandES, R, 'HEval', 10, 'alpha_level', alpha, ...
    'Models_id', ModelEval, 'PrintTable', false, 'DateStart', 20060201, ...
    'DateEnd', 20231130, 'ExcludeDates', [], ...
    'Decimals', 3, 'EvalDates', EvalDates_fz.dates_eval, ...
    'MCSLevel', SigLevel, 'Loss', 'FZ');

% Backtests
BT = VaRESBacktest(VaRandES, R, 'alpha_level', alpha, ...
    'Models_id', ModelEval, 'DateStart', 20060201, 'DateEnd', 20231130);

% Table for LaTeX
FZTab = FZ.LaTeX;
FZTab.Properties.VariableNames = strcat(FZTab.Properties.VariableNames,'_2');
disp([QS.LaTeX(:,1:3), FZTab(:,2:3), BT.LaTeX(:,2:end)])



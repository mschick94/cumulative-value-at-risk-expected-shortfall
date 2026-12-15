%% Estimation of portfolio h-step-ahead VaR and ES - Copula specifications
%  Minimum variance portfolio

% Change directory
cd 'C:/Users/Schick/Documents/Forschung/8_Portfolio_Var_ES_hstep'

close all
clc

% Directories
addpath('Data')
addpath(genpath('Code'));


%% Setup

% Load return data
clear
ReturnData = readtable('CTC_RET.xlsx','VariableNamingRule','preserve');
RVData     = load('Start_data_10_30_50_2002_2023.mat');

% K = 10, 30, or 50
K = 10;

% Specify assets (manually or by position in ReturnData) and extract data
% assets = {'AXP', 'BA'}; % Manually selecting assets by name
VarNames = ReturnData.Properties.VariableNames;
VarNames = VarNames(2:K+1);
assets = cellfun(@(x) x(2:end-1), VarNames, 'UniformOutput', false);
assets_q = strcat("'", assets, "'");
dates    = ReturnData.Var1;
R        = table2array(ReturnData(:, assets_q));

% Realized covariance matrices for HEAVY-model
if K == 10
    RV = RVData.RCOV_CTC_vech_10;
elseif K == 30
    RV = RVData.RCOV_CTC_vech_30;
elseif K == 50
    RV = RVData.RCOV_CTC_vech_50;
end

% Equally weighted portfolio
weightMat = load('Output\PortfolioWeights\GMV_WEIGHTS_FOR_VAR_ES_T_w_63.mat');
if K == 10
    weightMat = weightMat.w_mat_10;
elseif K == 30
    weightMat = weightMat.w_mat_30;
elseif K == 50
    weightMat = weightMat.w_mat_50;
end

% Rolling-window setting
reest_freq = 1000;    % re-estimate every 21 observations
WindLength = 1000;  % Window length

% Simulation set-up
Hsim = 10;
Msim = 100; %25000

% Number of workers for parallel computing 
NumberWorkers = 1; % 4


%%% Specify strings to handle model names 

% Specify models depending on marginal specifications estimated previously
MarginalModels = {'RiskMetrics_GARCH_norm', 'GJRGARCH_norm', ...
                  'GJRGARCH_t', 'GJRGARCH_skewt', 'GJRGARCH_laplace', ...
                  }; % Add marginal models here

% Specify models depending on copula specifications estimated previously
CopulaModels = {'CCC_norm', 'CCC_t', 'CCC_norm_empirical', ...
                % 'CCC_t_empirical',  ...
                % 'DCC_norm_empirical', ...
                % 'DCC_t'
                }; % Add Copula models here 



%% Rolling-window estimation of marginals and copula

%%% RiskMetrics with Gaussian and Student-t CCC Copula
EstOut = estimate_garch(R, 'dist', 'norm', 'WindLength', WindLength, ...
                        'ReestFreq', reest_freq, 'assets', assets, ...
                        'NumWorkers', NumberWorkers, 'dates', dates, ...
                        'RiskMetrics', true);

% Gaussian-CCC
estimate_copula(EstOut, 'copula_dist', 'norm',  'corr_model', 'CCC', ...
                'NumWorkers', NumberWorkers);


%%%% GJR-GARCH(1,1) with various distributions and CCC Copula

%%% GJR-GARCH-Normal 
EstOut = estimate_gjr_garch(R, 'dist', 'norm', ...
                            'WindLength', WindLength, ...
                            'ReestFreq', reest_freq, 'assets', assets, ...
                            'NumWorkers', NumberWorkers, 'dates', dates);

% Gaussian-CCC
estimate_copula(EstOut, 'copula_dist', 'norm',  'corr_model', 'CCC', ...
                'NumWorkers', NumberWorkers);

% Empirical 
estimate_copula(EstOut, 'copula_dist', 'norm', 'corr_model', 'CCC', ...
                'empirical_pits', true, 'NumWorkers', NumberWorkers);


%%% GJR-GARCH-t
EstOut = estimate_gjr_garch(R, 'dist', 't', 'WindLength', WindLength, ...
                            'ReestFreq', reest_freq, 'assets', assets, ...
                            'NumWorkers', NumberWorkers, 'dates', dates);

% t-CCC 
estimate_copula(EstOut, 'copula_dist', 't',  'corr_model', 'CCC', ...
                'NumWorkers', NumberWorkers);

%%% GJR-GARCH-Laplace
EstOut = estimate_gjr_garch(R, 'dist', 'laplace', ...
                            'WindLength', WindLength, ...
                            'ReestFreq', reest_freq, 'assets', assets, ...
                            'NumWorkers', NumberWorkers, 'dates', dates);

% t-CCC 
estimate_copula(EstOut, 'copula_dist', 't',  'corr_model', 'CCC', ...
                'NumWorkers', NumberWorkers);




%% Simulation of H-step ahead portfolio VaR and ES from copula models
clearvars -except R RV assets MarginalModels weightMat NumberWorkers ...
                  dates Hsim Msim MarginalModels CopulaModels

% Load all combinations of variance models, assets, and copulas
EstOut = read_copula_est_results(MarginalModels,CopulaModels,assets);
% Check warnings, some specs are supposed to be missing, e.g. the empirical 
% distribution should only feature normal marginals and a Gaussian Copula!

% Simulate H-step ahead returns for all models in EstOut and compute Var/ES
alpha = [0.01, 0.025];
VaRandES = simulate_all_var_es(EstOut, R, weightMat, alpha, ...
                               'H', Hsim, 'M', Msim, ...
                               'NumWorkers', NumberWorkers, ...
                               'RV', RV, 'PFName', 'MVPF', ...
                               'OutputName', 'MVPortfolio');


% GJR-GARCH on equally weighted portfolio

% Equally weighted PF returns
dists = {'norm', 't', 'skewt', 'laplace'};

% GJR-GARCH benchmarks
for d = 1:length(dists)
    VaRandES = pf_garch_benchmark(dists{d}, R, weightMat, VaRandES, ...
        VaRandES.WindLength, VaRandES.ReestFreq, assets, dates, ...
        NumberWorkers, Hsim, Msim, 'GJR', true, 'PFName', 'MVPF');
end

% GJR-GARCH empirical
VaRandES = pf_garch_benchmark('norm', R, weightMat, VaRandES, ...
    VaRandES.WindLength, VaRandES.ReestFreq, assets, dates, ...
    NumberWorkers, Hsim, Msim, 'EmpiricalPits', true, 'GJR', true, ...
    'PFName', 'Uni_MVPF');


% Shut down parallel pool
if NumberWorkers > 1
    pool = gcp('nocreate');
    delete(pool);
end


% VaRandES already saved inside simulate_all_var_es
% Re-save with PF benchmarks added
assets_str = strjoin(assets, '_');
filename   = sprintf('Output/VaRandES/VaRandES_MVPortfolio_%s.mat', ...
                     assets_str);
save(filename, 'VaRandES');

% Rename file for convenience
K = max(size(VaRandES.assets));
filename_short = sprintf('Output/VaRandES/VaRandES_MVPortfolio_K_%d.mat', K);

% 'f' = overwrite if it exists
[ok, msg] = movefile(filename, filename_short, 'f');
if ~ok
    warning('Rename failed: %s', msg);
end


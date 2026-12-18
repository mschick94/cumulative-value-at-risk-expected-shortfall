function FZEvalTable = score_fz(VaRES, R, varargin)
%SCORE_FZ Compute Fissler-Ziegel (FZ) loss scores for VaR and ES forecasts
% and perform Model Confidence Set (MCS) evaluation across models.
%
%   FZEvalTable = SCORE_FZ(VaRES, R) evaluates VaR and ES forecasts using
%   the jointly consistent FZ scoring function from Patton, Ziegel & Chen
%   (2019) and applies the MCS procedure of Hansen, Lunde & Nason (2011) to
%   identify the set of superior models.
%
%   The FZ loss at time t is:
%       S_t = -1/(alpha*ES_t) * 1(r_t <= VaR_t) * (VaR_t - r_t)
%             + VaR_t/ES_t + log(-ES_t) - 1
%   where VaR and ES are reported as negative numbers (left tail).
%   Lower average loss indicates better forecast performance.
%
%   INPUTS (required):
%       VaRES : Struct, output from simulate_all_var_es. Must contain:
%               .VaR        - (T x J x 1 x P) VaR forecasts, negative values
%               .ES         - (T x J x 1 x P) ES forecasts, negative values
%               .Models     - (J x 1) cell array of model names
%               .alpha      - (1 x P) significance levels
%               .PFweights  - (1 x K) portfolio weights
%               .WindLength - estimation window length
%               .dates      - (T x 1) date vector
%               .H          - actual simulation horizon
%       R     : (T x K) matrix of observed asset returns
%
%   INPUTS (optional name-value):
%       'HEval'        : Vector of forecast horizons to evaluate
%                        (default: all available horizons)
%                        Note: Only handles h = H so far!
%       'alpha_level'  : Scalar, VaR/ES level if multiple levels in VaRES
%                        (default: 1st level in VaRES)
%       'Models_id'    : Vector of model positions if only subset evaluated
%                        (default: all models)
%       'DateStart'    : Scalar, start date of evaluation sample
%                        (default: WindLength + 1)
%       'DateEnd'      : Scalar, end date of evaluation sample
%                        (default: T - H_max + 1)
%       'ExcludeDates' : (Nx2) matrix of [start_date, end_date] pairs to
%                        exclude. Uses conservative convention: last date
%                        <= start and first date >= end (default: [])
%       'EvalDates'    : (Tx1) vector of dates to use for evaluation.
%                        If provided, overrides DateStart/DateEnd and
%                        ExcludeQuant — applied via intersect with
%                        dates_eval. Warning if lengths don't match.
%                        (default: [])
%       'ExcludeQuant' : Scalar, quantile threshold for excluding extreme
%                        loss-spread days. Days where max-min cross-
%                        sectional loss difference exceeds this quantile
%                        are excluded. Apply consistently across models
%                        by determining EvalDates from all models first.
%                        (default: [])
%       'Loss'         : 'FZ' for FZ loss; 'QS' for tick loss
%       'MCSTest'      : Logical, perform MCS test (default: true)
%       'BlockLength'  : Scalar, fixed block length for MCS bootstrap.
%                        If empty, data-driven via max significant ACF lag
%                        (default: [])
%       'NBootstrap'   : Scalar, bootstrap replications (default: 50000)
%       'Decimals'     : Scalar, decimal places in LaTeX table (default: 2)
%       'MCSLevel'     : Scalar, MCS confidence level (default: 0.9)
%       'PrintTable'   : Logical, display table in output window 
%                       (default: true)
%
%   OUTPUT:
%       FZEvalTable : Struct containing:
%                     .alpha_level - significance level used
%                     .PFweights   - portfolio weights used
%                     .WindLength  - estimation window length
%                     .T_eval      - number of evaluation observations
%                     .dates_eval  - dates of evaluation sample
%                     .assets      - asset names
%                     .H           - evaluated horizons
%                     .LaTeX       - MATLAB table with LaTeX-formatted loss
%                                    strings, bold best model, grey MCS
%                                    survivors (only if MCSTest=true)
%                     .Losses      - MATLAB table with numeric mean losses,
%                                    models as rows, horizons as columns
%                                    (only if MCSTest=true)
%
%   NOTES:
%       - Block length for MCS bootstrap: max significant ACF lag across
%         all models, capped at max(floor(T^(1/3)), 2*H_max)
%       - Realized cumulative PF returns constructed as
%         r_t^PF(h) = sum(R(t:t+h-1,:) * w') aligned at forecast origin t
%       - EvalDates workflow: run score_fz once with all models and
%         ExcludeQuant to obtain FZEvalTable.dates_eval, then pass as
%         EvalDates to all subsequent evaluations for consistent samples
%       - Requires MCS from Kevin Sheppard's MFE Toolbox:
%         https://www.mathworks.com/matlabcentral/fileexchange/170381
%       - Requires \usepackage{colortbl} for LaTeX cellcolor shading
%       - Implementation only supports h = H, for h = 1,...,H from return
%         simulations
%
%   REFERENCES:
%       Patton, A., Ziegel, J., Chen, R. (2019). Dynamic semiparametric
%       models for expected shortfall (and Value-at-Risk). Journal of
%       Econometrics, 211(2), 388-413.
%
%       Hansen, P., Lunde, A., Nason, J. (2011). The model confidence set.
%       Econometrica, 79(2), 453-497.


% Name-value inputs
p = inputParser;
addParameter(p, 'HEval',        []); 
addParameter(p, 'alpha_level',  []);
addParameter(p, 'Models_id',    []);
addParameter(p, 'DateStart',    []);
addParameter(p, 'DateEnd',      []);
addParameter(p, 'ExcludeDates', []);
addParameter(p, 'EvalDates',    []);
addParameter(p, 'ExcludeQuant', []);
addParameter(p, 'Loss',         'FZ');   % 'FZ' or 'QS'
addParameter(p, 'MCSTest',      true)
addParameter(p, 'BlockLength',  []);
addParameter(p, 'NBootstrap',   50000);
addParameter(p, 'Decimals',     2);
addParameter(p, 'MCSLevel',     0.1);
addParameter(p, 'PrintTable',   true);
addParameter(p, 'pfWeights',    'equal');
parse(p, varargin{:});

HEval        = p.Results.HEval;
alpha_level  = p.Results.alpha_level;
Models_id    = p.Results.Models_id;
DateStart    = p.Results.DateStart;
DateEnd      = p.Results.DateEnd;
EvalDates    = p.Results.EvalDates;
ExcludeDates = p.Results.ExcludeDates;
ExcludeQuant = p.Results.ExcludeQuant;
Loss         = p.Results.Loss;
MCSTest      = p.Results.MCSTest;
BlockLength  = p.Results.BlockLength;
NBootstrap   = p.Results.NBootstrap;
Decimals     = p.Results.Decimals;
MCSLevel     = p.Results.MCSLevel;
PrintTable   = p.Results.PrintTable;

% Read out all model names considered and general set up
ModelNames = VaRES.Models;
J          = max(size(ModelNames));
alpha      = VaRES.alpha;
PFweights  = VaRES.PFweights;
WindLength = VaRES.WindLength;
dates      = VaRES.dates;


% % Forecast horizons to evaluate (default is 1, ..., H)
% n_h = size(VaRES.VaR, 3);   % 1 or H depending on what was stored
% 
% if isempty(HEval)
%     if n_h == 1
%         HEval = VaRES.H;    % only h=H stored, evaluate at h=H
%     else
%         HEval = 1:n_h;      % full term structure stored, evaluate all
%     end                     % otherwise, horizons provided in vector HEval 
% end
% 
% if any(HEval > VaRES.H)
%     warning(['score_fz: HEval contains horizons exceeding H=%d ' ...
%              '— clipping to H'], VaRES.H);
%     HEval = HEval(HEval <= VaRES.H);
% end
% Hlength = max(size(HEval));

% ONLY h = H used in this project so far; can be made flexible again later!
H_max = max(HEval);
if isempty(HEval)
    HEval = VaRES.H;
end
Hlength = 1; % Only one horizon provided to this function!
n_h     = 1;

% % Cumulative PF returns up to max horizon needed
% H_max          = max(HEval);
% CumActualPFRet = NaN(T, H_max);
% CumSum         = cumsum(ActualPFRet);
% for h = 1:H_max
%     CumActualPFRet(1:T-h+1, h) = CumSum(h:T) - [0; CumSum(1:T-h)];
% end

% Compute actual PF returns
[T, K] = size(R);
if isvector(PFweights)
    w = PFweights(:)' .* ones(T,1);
else
    w = PFweights;
    assert(isequal(size(w), [T K]), 'Weight matrix must be TxK.');
end

CR = cumsum(R, 1);
RS = NaN(T, K);
RS(1:T-HEval+1, :) = CR(HEval:T, :) - [zeros(1,K); CR(1:T-HEval, :)];
CumActualPFRet     = sum(RS .* w, 2);

% Read out VaR and ES level
if isempty(alpha_level)
    alpha_test = alpha(1);
    alpha_ind  = 1;
else
    alpha_ind  = find(alpha_level == alpha);
    alpha_test = alpha(alpha_ind);
end

if isempty(alpha_ind)
    error('score_fz: alpha level not found in estimation results');
end

% Read out model forecasts of VaR and ES at alpha_test level
if isempty(Models_id)
    Models_id = 1:J;
else
    J = length(Models_id);
end
VaRmat = VaRES.VaR(:, Models_id, alpha_ind);
ESmat  = VaRES.ES(:, Models_id, alpha_ind);


% Compute FZ losses from Patton et al. (2019) for specified horizons h = H
LossMat = NaN(T, J, Hlength); % same as NaN(T, J); 
for i = 1:Hlength  % Hlength = 1!

    h = HEval(i);         % actual forecast horizon
    h_idx = min(h, n_h);  % maps actual horizon to array index (if n_h=1)

    hStepVaRmat = VaRmat(:, :, h_idx);  % (T x J)
    hStepESmat  = ESmat(:, :, h_idx);   % (T x J)

    % Realized cumulative PF returns at horizon h
    ActualCumPFRet = CumActualPFRet(:, h_idx);

    switch Loss
        case 'FZ'
            % FZ Loss computed as two parts, i.e., FirstSum + SecondSum
            VaRNegidx      = ActualCumPFRet <= hStepVaRmat;
            IndVaRMinusRet = VaRNegidx .* (hStepVaRmat - ActualCumPFRet);
            FirstSum  = - 1/alpha_test * IndVaRMinusRet ./ hStepESmat;
            SecondSum = hStepVaRmat ./ hStepESmat + log(-hStepESmat) - 1;
            LossMat(:, :, i) = FirstSum + SecondSum;
        case 'QS'
            % Quantile Score for VaR only
            hits    = ActualCumPFRet <= hStepVaRmat;
            LossMat = (hits - alpha_test) .* (hStepVaRmat-ActualCumPFRet);
        otherwise
            error(['score_fz: unknown Loss ''%s''. Expected ''FZ'' ' ...
                   'or ''QS'''], Loss);
    end
end

% Determine evaluation sample
if ~isempty(DateStart)
    t_start_eval = find(dates == DateStart, 1);
else
    t_start_eval = WindLength + 1;
end

if ~isempty(DateEnd)
    t_end_eval = find(dates == DateEnd, 1);
else
    t_end_eval = T - H_max + 1;
end

if ~isempty(DateStart) && (t_start_eval < WindLength + 1)
    warning(['score_fz: DateStart is within burn-in period — results ' ...
             'may contain NaN']);
end
if ~isempty(DateEnd) && (t_end_eval > T - H_max + 1)
    warning(['score_fz: DateEnd too close to end of sample — results ' ...
             'may contain NaN']);
end
if isempty(t_start_eval) || isempty(t_end_eval)
    error('score_fz: DateStart or DateEnd not found in dates vector');
end

% Only keep losses over the evaluation sample
LossMat    = LossMat(t_start_eval:t_end_eval, :, :);
dates_eval = dates(t_start_eval:t_end_eval);
T_eval     = size(dates_eval,1);

% Exclude specified date ranges
if ~isempty(ExcludeDates)
    excl_ind = false(T_eval, 1);
    for i = 1:size(ExcludeDates, 1)
        % Last date equal or smaller than start
        t_excl_start = find(dates_eval <= ExcludeDates(i,1), 1, 'last');
        % First date equal or after end
        t_excl_end   = find(dates_eval >= ExcludeDates(i,2), 1, 'first');
        if isempty(t_excl_start) || isempty(t_excl_end)
            warning(['score_fz: ExcludeDates row %d outside ' ...
                     'evaluation sample — skipping'], i);
            continue
        end
        excl_ind(t_excl_start:t_excl_end) = true;
    end
    LossMat    = LossMat(~excl_ind, :, :);
    dates_eval = dates_eval(~excl_ind);
    T_eval     = size(dates_eval, 1);
    % fprintf('score_fz: excluded %d observations\n', sum(excl_ind));
end


% If eval_dates provided externally, use directly
if ~isempty(EvalDates)
    % Find matching indices in dates_eval
    [~, keep_idx] = intersect(dates_eval, EvalDates);
    keep_idx   = sort(keep_idx);   % maintain chronological order
    LossMat    = LossMat(keep_idx, :, :);
    dates_eval = dates_eval(keep_idx);
    T_eval     = size(dates_eval, 1);
    % Sanity check
    if T_eval ~= length(EvalDates)
        warning(['score_fz: eval_dates provided has %d dates but only ' ...
                 '%d found in evaluation sample — some dates may be ' ...
                 'outside sample or already excluded'], ...
                 length(EvalDates), T_eval);
    end
end


% % Quick and dirty inspection at losses
% figure
% plot(dates_eval, LossMat(:,1:end))
% LossMat_before_cur = LossMat;

% Exclude extreme losses/loss differences
if ~isempty(ExcludeQuant) && isempty(EvalDates)
    % % Exclude periods with largest loss differentials
    % MaxLossDiff  = max(LossMat, [], 2) - min(LossMat, [], 2);
    % QuantDropInd = (MaxLossDiff > quantile(MaxLossDiff, 1-ExcludeQuant));
    % LossMat      = LossMat(~QuantDropInd,:);
    % dates_eval   = dates_eval(~QuantDropInd);
    % T_eval       = size(LossMat,1);


    % Exclude days where most models performed exceptionally bad
    CombNr      = sum(J-1:-1:1);
    LossAllComb = NaN(T_eval, CombNr);
    c = 1;
    for i = 1:J
        for j = i+1:J
            LossAllComb(:,c) = abs( LossMat(:,i) - LossMat(:,j) );
            c                = c + 1;
        end
    end

    MedianLossDiff = median(LossAllComb, 2); 
    QuantDropInd   = MedianLossDiff > quantile(MedianLossDiff, 1-ExcludeQuant);
    LossMat        = LossMat(~QuantDropInd, :);
    dates_eval     = dates_eval(~QuantDropInd);
    T_eval         = size(LossMat, 1);

    % figure
    % plot(LossMat_before_cur)
    % hold on
    % yline(quantile(MaxLossDiff, 1-ExcludeQuant))
    % 
    % figure
    % plot(LossMat)
end


% Safety check: LossMat should not contain NaNs
if any(isnan(LossMat(:)))
    warning(['score_fz: NaN values found in LossMat after evaluation ' ...
             'sample restriction; check t_start_eval and t_end_eval']);
end


% Pack additional information
FZEvalTable.alpha_level = alpha_test;
FZEvalTable.PFweights   = PFweights;
FZEvalTable.WindLength  = WindLength;
FZEvalTable.T_eval      = T_eval;
FZEvalTable.dates_eval  = dates_eval;
FZEvalTable.assets      = VaRES.assets;
FZEvalTable.H           = HEval;

if ~MCSTest
    return
end

% Forecast evaluation for specified horizons h
includedMCS = cell(Hlength, 1);
for i = 1:Hlength
    hLossMat = LossMat(:, :, i);

    % Block length for bootstrap
    lags    = 1;
    max_lag = max(floor(T_eval^(1/3)), 2*H_max);
    if isempty(BlockLength)
        conf = 1.96 / sqrt(T_eval);
        for j = 1:J
            acf_j    = autocorr(hLossMat(:,j), 'NumLags', max_lag);
            sig_lags = find(abs(acf_j(2:end)) > conf);
            if ~isempty(sig_lags)
                lags = max(lags, max(sig_lags));
            end
        end
    else
        lags = BlockLength;
    end

    % MCS
    includedMCS{i} = mcs(hLossMat, MCSLevel, NBootstrap, lags, 'BLOCK');

end

% Compute average losses per horizon h and construct LaTeX formatted table
meanLosses = reshape(mean(LossMat, 1), J, Hlength);  
FZEvalTable.LaTeX = print_latex_losses(meanLosses, includedMCS, ...
    ModelNames(Models_id), HEval, T_eval, Decimals, PrintTable);

% Numeric summary table
h_col_names = arrayfun(@(h) sprintf('h%d', h), HEval, ...
                                    'UniformOutput', false);
NumericTab = array2table(meanLosses, 'RowNames', ModelNames(Models_id), ...
                         'VariableNames', h_col_names);
FZEvalTable.Losses = NumericTab;

end



function Tab = print_latex_losses(mean_losses, includedModels, ...
    ModelNames, HEval, T, decimals, PrintTable)
%PRINT_LATEX_LOSSES Print LaTeX table body for VaR/ES forecast evaluation
% with MCS highlighting and bold letters for best model.
%
%   INPUTS:
%       mean_losses    : (J x Hlength) mean FZ losses per model and horizon
%       includedModels : (Hlength x 1) cell array of MCS survivor indices
%       ModelNames     : (J x 1) cell array of model names
%       T              : Evaluation sample size
%       HEval          : (1 x Hlength) vector of evaluated horizons
%       decimals       : scalar, number of decimal places
%       PrintTable     : if true, print LaTeX table to output window
%
%   OUTPUT:
%       Tab : MATLAB table with LaTeX-formatted loss strings, MCS shading
%             and bold letters for best model per horizon. Each row is a
%             valid LaTeX table row ready for copy-pasting. Columns contain
%             model names, ampersand separators, formatted loss strings,
%             and row terminators (\\). Tab is also displayed via disp().
%
%   NOTES:
%       - Lower loss is better — bold indicates best model per horizon
%       - Grey shading via \cellcolor{gray} indicates MCS inclusion
%       - Column names are display-only and not part of LaTeX output
%       - Requires \usepackage{colortbl} in LaTeX preamble for cellcolor:
%         \usepackage{colortbl}
%         \definecolor{gray}{rgb}{0.90, 0.90, 0.90}

J          = size(mean_losses, 1);
Hlength    = size(mean_losses, 2);
format_str = sprintf('%%.%df', decimals);

% Find best model per horizon
[~, bold_ind] = min(mean_losses, [], 1);   % (1 x Hlength)

% Build string table
% Structure: model_name | & | cell_str | & | cell_str | ... | cell_str | \\
n_cols    = 2 * Hlength + 2;
table_str = strings(J, n_cols);

% Model names, first & and final \\
table_str(:, 1)   = string(ModelNames);
table_str(:, 2)   = '&';
table_str(:, end) = '\\';

% Fill cell strings and & separators — col=3 since cols 1,2 are name and &
col = 3;
for i = 1:Hlength
    for j = 1:J
        val     = mean_losses(j, i);
        num_str = sprintf(format_str, val);
        is_bold = (j == bold_ind(i));
        is_grey = ismember(j, includedModels{i});

        if is_bold && is_grey
            cell_str = ['\cellcolor{gray}\textbf{' num_str '}'];
        elseif is_bold
            cell_str = ['\textbf{' num_str '}'];
        elseif is_grey
            cell_str = ['\cellcolor{gray}' num_str];
        else
            cell_str = num_str;
        end
        table_str(j, col) = cell_str;
    end
    if i < Hlength
        table_str(:, col+1) = '&';
        col = col + 2;
    end
end

% Add T row at bottom
T_row = strings(1, n_cols);
T_row(1)   = 'T';
T_row(2)   = '&';
T_row(end) = '\\';
% Fill T value
for i = 1:Hlength
    T_row(2*i+1) = sprintf('%d', T);
end
if Hlength > 1
    for i = 1:Hlength-1
        T_row(2*i+2) = '&';
    end
end
table_str = [table_str; T_row];

% Convert to table with categorical columns to remove quotes in display
Tab = array2table(table_str);
for i = 1:n_cols
    Tab.(i) = categorical(Tab.(i));
end

% Add column names
col_names      = cell(1, n_cols);
col_names{1}   = 'Model';
col_names{end} = 'newline';
col_names{2}   = 'amp1';
for i = 1:Hlength
    col_names{2*i+1} = sprintf('h%d', HEval(i));
    if i < Hlength
        col_names{2*i+2} = sprintf('amp%d', i+1);
    end
end

Tab.Properties.VariableNames = col_names;

% Print LaTeX table
if PrintTable
    disp(Tab)
end

end